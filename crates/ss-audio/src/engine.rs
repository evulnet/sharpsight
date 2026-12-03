//! The audio thread's side: takes queued frames, stretches them to the speed, applies volume
//! and night mode, and works out which media time each written frame carries, for the clock.
//!
//! It runs inside the device callback (or the stand-in when there's no device), so it never
//! allocates or blocks: every buffer is sized up front.
//!
//! At 1x frames go straight through ("plain"). Otherwise they go through the stretcher,
//! whose output lags its input by a fixed amount. To change between the two without a gap
//! or a jump, the stretcher is primed so that its output, once it starts, lines up with
//! where plain playback will be by then; plain sound carries on until that point and the
//! two are crossfaded. Going back, the stretcher runs at 1x until its output lines up with
//! the input again, and plain playback picks up from there.
//!
//! The stretcher's output doesn't keep the input's phase, so a crossfade between the two
//! at exactly matching times can cancel out (a tone may come out inverted). Each crossfade
//! is therefore nudged by up to `ALIGN_SECS`, to where the two waveforms match best, the
//! way WSOLA splices. The clock follows the nudge, so it stays exact.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use anyhow::Result;
use rtrb::Consumer;

use crate::Shared;
use crate::clock::Snapshot;
use crate::dsp::Dsp;
use crate::feed::Marker;
use crate::stretch::Stretcher;

/// Frames rendered per step. It bounds the scratch buffers and how finely modes change.
pub(crate) const CHUNK: usize = 512;
/// Input frames one step can need, at 4x.
const MAX_IN: usize = CHUNK * 4 + 2;
/// The crossfade between plain and stretched sound.
const XFADE_SECS: f64 = 0.02;
/// Timeline starts remembered, for timing the frames in the window.
const ANCHORS: usize = 64;
/// (output frame, processing position) points remembered, for timing stretched output.
const HISTORY: usize = 512;
/// How far a crossfade may be nudged to line the waveforms up: a period of 100 Hz.
const ALIGN_SECS: f64 = 0.01;
/// How much of the start of a crossfade is compared, to choose the nudge.
const MATCH_SECS: f64 = 0.01;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Plain,
    /// Leaving 1x: the stretcher is running, and its output fades in from (stretched)
    /// output frame `xfade` while plain sound carries on until then.
    Warmup {
        xfade: u64,
    },
    Stretch,
    /// Returning to 1x: the stretcher runs at 1x until the output frames being played,
    /// from `until`, were all made at 1x, which is when they line up with plain reading.
    Settle {
        until: u64,
    },
    /// Fading from stretched back to plain sound, from output frame `from`.
    Unwind {
        from: u64,
    },
}

/// Recent input frames by absolute index, with room for look-ahead (the stretcher reads
/// ahead of what's heard) and history (priming the stretcher reads behind).
struct Window {
    buf: Vec<f32>,
    cap: u64,
    channels: usize,
    start: u64,
    end: u64,
}

impl Window {
    fn new(frames: usize, channels: usize) -> Self {
        Self { buf: vec![0.0; frames * channels], cap: frames as u64, channels, start: 0, end: 0 }
    }

    fn reset(&mut self, at: u64) {
        self.start = at;
        self.end = at;
    }

    /// Frames `from..to` into `dst`.
    fn copy(&self, from: u64, to: u64, dst: &mut [f32]) {
        debug_assert!(
            from >= self.start && to <= self.end && from <= to,
            "{from}..{to} of {}..{}",
            self.start,
            self.end
        );
        let ch = self.channels;
        let n = (to - from) as usize;
        let i = (from % self.cap) as usize;
        let first = n.min(self.cap as usize - i);
        dst[..first * ch].copy_from_slice(&self.buf[i * ch..(i + first) * ch]);
        dst[first * ch..n * ch].copy_from_slice(&self.buf[..(n - first) * ch]);
    }

    /// Appends whole frames, forgetting the oldest beyond capacity.
    fn append(&mut self, mut src: &[f32]) {
        let ch = self.channels;
        while !src.is_empty() {
            let i = (self.end % self.cap) as usize;
            let k = (src.len() / ch).min(self.cap as usize - i);
            self.buf[i * ch..(i + k) * ch].copy_from_slice(&src[..k * ch]);
            src = &src[k * ch..];
            self.end += k as u64;
        }
        self.start = self.start.max(self.end.saturating_sub(self.cap));
    }
}

pub(crate) struct Engine {
    shared: Arc<Shared>,
    channels: usize,
    rate: f64,
    samples: Consumer<f32>,
    markers: Consumer<Marker>,
    /// The flush generation being played.
    generation: u64,
    /// Where this generation's frames start in the queue, once its marker has arrived.
    start: Option<u64>,
    /// Older generations' frames are all gone and the window starts at `start`.
    positioned: bool,
    /// When this generation first had something to play, while waiting to fill up a bit.
    waiting_since: Option<i64>,
    /// Frames taken from the queue, ever (older generations' included).
    pulled: u64,
    /// Timeline starts (frame index, media time) of this generation, oldest first.
    anchors: VecDeque<(u64, f64)>,
    window: Window,
    mode: Mode,
    /// The next input frame plain playback reads.
    read: u64,
    /// The next input frame the stretcher takes.
    feed: u64,
    /// The fraction of an input frame owed to the stretcher.
    frac: f64,
    stretcher: Stretcher,
    in_latency: u64,
    out_latency: u64,
    preroll: u64,
    xfade: u64,
    /// Stretcher output frames played (or skipped) since it was primed.
    out: u64,
    /// Stretcher output frames made since it was primed: `out` plus what's in `pending`.
    made: u64,
    /// Stretched frames made but not played yet. Crossfades look ahead into it.
    pending: Vec<f32>,
    /// (stretcher output frame, processing position as an input frame), oldest first.
    history: VecDeque<(u64, f64)>,
    /// `ALIGN_SECS` and `MATCH_SECS` in frames.
    align: usize,
    matching: usize,
    /// Scratch for choosing a nudge: the waveform held still, and the one slid along it.
    fixed: Vec<f32>,
    sliding: Vec<f32>,
    dsp: Dsp,
    /// For each device channel, which of ours it plays, when the orders differ.
    map: Option<Vec<usize>>,
    plain: Vec<f32>,
    stretched: Vec<f32>,
    input: Vec<f32>,
    mix: Vec<f32>,
    /// Sound has been heard in this generation.
    started: bool,
    /// It ran dry after starting. That's counted as an underrun when sound resumes, so
    /// running out at the end isn't one.
    starved: bool,
    /// The last callback wrote sound right to its end.
    continuous: bool,
    first_heard: i64,
    first_media: f64,
    last_slope: f64,
}

/// What one step wrote to `mix`: `real` frames of sound (the rest is silence), covering
/// input positions `from..to`.
struct Step {
    real: usize,
    from: f64,
    to: f64,
}

const NOTHING: Step = Step { real: 0, from: 0.0, to: 0.0 };

/// Before sound first plays in a generation, wait for this much to be queued (or for
/// `PRIME_WAIT`, in case that's all there is), so a seek doesn't start with an underrun.
const PRIME_SECS: f64 = 0.04;
const PRIME_WAIT: i64 = 100_000_000;

impl Engine {
    pub fn new(
        shared: Arc<Shared>,
        samples: Consumer<f32>,
        markers: Consumer<Marker>,
        map: Option<Vec<usize>>,
    ) -> Result<Self> {
        let channels = shared.channels as usize;
        let rate = shared.rate;
        let stretcher = Stretcher::new(channels, rate)?;
        let (in_latency, out_latency, preroll) =
            (stretcher.input_latency() as u64, stretcher.output_latency() as u64, stretcher.preroll() as u64);
        let align = (ALIGN_SECS * rate as f64) as usize;
        let matching = ((MATCH_SECS * rate as f64) as usize).max(1);
        // What priming renders ahead: up to the crossfade, the nudge and the part compared.
        let ahead = out_latency as usize + align + matching;
        // History for priming plus look-ahead at 4x, with plenty to spare.
        let window = (preroll + in_latency) as usize + 4 * (ahead + MAX_IN) + rate as usize / 2;
        Ok(Self {
            channels,
            rate: rate as f64,
            samples,
            markers,
            generation: shared.generation.load(Ordering::Acquire),
            start: None,
            positioned: false,
            waiting_since: None,
            pulled: 0,
            anchors: VecDeque::with_capacity(ANCHORS),
            window: Window::new(window, channels),
            mode: Mode::Plain,
            read: 0,
            feed: 0,
            frac: 0.0,
            stretcher,
            in_latency,
            out_latency,
            preroll,
            xfade: ((XFADE_SECS * rate as f64) as u64).max(1),
            out: 0,
            made: 0,
            pending: Vec::with_capacity((ahead + 2 * CHUNK) * channels),
            history: VecDeque::with_capacity(HISTORY),
            align,
            matching,
            fixed: vec![0.0; matching * channels],
            sliding: vec![0.0; (matching + align) * channels],
            dsp: Dsp::new(channels, rate, shared.gain()),
            map,
            plain: vec![0.0; CHUNK * channels],
            stretched: vec![0.0; CHUNK * channels],
            input: vec![0.0; (MAX_IN + preroll as usize) * channels],
            mix: vec![0.0; CHUNK * channels],
            started: false,
            starved: false,
            continuous: false,
            first_heard: 0,
            first_media: 0.0,
            last_slope: 1.0,
            shared,
        })
    }

    /// Fills a device buffer and publishes the clock for it. `now` is when the callback
    /// ran and `latency` how long until its first frame is heard, in nanoseconds on the
    /// shared epoch.
    pub fn fill<T: cpal::SizedSample + cpal::FromSample<f32>>(&mut self, out: &mut [T], now: i64, latency: i64) {
        let shared = self.shared.clone();
        shared.latency_ns.store(latency, Ordering::Relaxed);
        self.sync();
        let ch = self.channels;
        let frames = out.len() / ch;
        if !shared.playing.load(Ordering::Relaxed) || !self.primed(now) {
            out.fill(T::from_sample(0.0f32));
            self.continuous = false;
            return;
        }
        let (gain, night, speed) = (shared.gain(), shared.night.load(Ordering::Relaxed), shared.speed());
        let (mut first, mut end, mut real, mut short) = (None, None, 0, false);
        for chunk in out.chunks_mut(CHUNK * ch) {
            let n = chunk.len() / ch;
            let step = if short { NOTHING } else { self.step(n, speed) };
            if step.real > 0 {
                first = first.or_else(|| self.media(step.from));
                end = self.media(step.to).or(end);
                real += step.real;
            }
            short |= step.real < n;
            let mix = &mut self.mix[..n * ch];
            mix[step.real * ch..].fill(0.0);
            if !shared.bitstream {
                self.dsp.process(mix, gain, night);
            } else if gain == 0.0 {
                // Muted: silence, which the receiver takes as no sound.
                mix.fill(0.0);
            }
            match &self.map {
                None => chunk.iter_mut().zip(mix.iter()).for_each(|(d, s)| *d = T::from_sample(*s)),
                Some(map) => {
                    for (d, s) in chunk.chunks_exact_mut(ch).zip(mix.chunks_exact(ch)) {
                        d.iter_mut().zip(map).for_each(|(d, &i)| *d = T::from_sample(s[i]));
                    }
                }
            }
        }
        if real > 0 && self.starved {
            shared.underruns.fetch_add(1, Ordering::Relaxed);
            self.starved = false;
        }
        let heard_at = now + latency;
        if let (Some(first), Some(end)) = (first, end) {
            if !self.started {
                self.started = true;
                self.first_heard = heard_at;
                self.first_media = first;
            }
            let slope = (end - first) / (real as f64 / self.rate);
            shared.clock.store(&Snapshot {
                generation: self.generation,
                heard_at,
                media: first,
                slope,
                end,
                first_heard: self.first_heard,
                first_media: self.first_media,
                prev_slope: self.last_slope,
                continuous: self.continuous,
            });
            self.last_slope = slope;
        }
        self.starved |= self.started && real < frames;
        self.continuous = real == frames;
        let heard = if matches!(self.mode, Mode::Plain) { self.read } else { self.feed };
        shared.ahead.store(self.window.end.saturating_sub(heard), Ordering::Relaxed);
    }

    /// Catches up with `flush`: drops older generations' frames and starts afresh.
    fn sync(&mut self) {
        let generation = self.shared.generation.load(Ordering::Acquire);
        if generation != self.generation {
            self.generation = generation;
            self.start = None;
            self.positioned = false;
            self.waiting_since = None;
            self.anchors.clear();
            self.history.clear();
            self.mode = Mode::Plain;
            self.frac = 0.0;
            self.started = false;
            self.starved = false;
            self.continuous = false;
        }
        if self.positioned {
            return;
        }
        // Count the queued frames before looking at the markers: the decoder pushes a
        // generation's marker before its frames, so if any of them are counted here the
        // marker is there to be seen. Without it, everything counted is old.
        let available = (self.samples.slots() / self.channels) as u64;
        if self.start.is_none() {
            while let Ok(&m) = self.markers.peek() {
                if m.generation < self.generation {
                    let _ = self.markers.pop();
                    continue;
                }
                if m.generation == self.generation {
                    self.start = Some(m.at);
                    self.anchors.push_back((m.at, m.pts));
                    let _ = self.markers.pop();
                }
                break;
            }
        }
        let to = self.start.unwrap_or(self.pulled + available);
        self.discard(to.saturating_sub(self.pulled).min(available));
        if self.start == Some(self.pulled) {
            self.window.reset(self.pulled);
            self.read = self.pulled;
            self.feed = self.pulled;
            self.positioned = true;
        }
    }

    fn discard(&mut self, frames: u64) {
        if frames > 0
            && let Ok(chunk) = self.samples.read_chunk(frames as usize * self.channels)
        {
            chunk.commit_all();
            self.pulled += frames;
        }
    }

    /// Whether to start (or carry on) playing this generation.
    fn primed(&mut self, now: i64) -> bool {
        if !self.positioned {
            return false;
        }
        if self.started {
            return true;
        }
        let have = (self.window.end - self.read) + (self.samples.slots() / self.channels) as u64;
        if have == 0 {
            return false;
        }
        let since = *self.waiting_since.get_or_insert(now);
        have as f64 >= PRIME_SECS * self.rate || now - since >= PRIME_WAIT
    }

    /// Brings frames up to `need` (or as many as there are) into the window, noting the
    /// timeline starts they pass and stopping short of a newer generation's frames.
    fn pull(&mut self, need: u64) {
        let ch = self.channels;
        while self.window.end < need {
            // Counted first, for the reason in `sync`.
            let available = (self.samples.slots() / ch) as u64;
            let mut limit = need;
            while let Ok(&m) = self.markers.peek() {
                if m.generation < self.generation {
                    let _ = self.markers.pop();
                    continue;
                }
                if m.generation == self.generation && m.at <= self.window.end {
                    if self.anchors.len() == ANCHORS {
                        self.anchors.pop_front();
                    }
                    self.anchors.push_back((m.at, m.pts));
                    let _ = self.markers.pop();
                    continue;
                }
                limit = limit.min(m.at);
                break;
            }
            let n = limit.saturating_sub(self.window.end).min(available) as usize;
            if n == 0 {
                break;
            }
            let Ok(chunk) = self.samples.read_chunk(n * ch) else { break };
            let (a, b) = chunk.as_slices();
            self.window.append(a);
            self.window.append(b);
            chunk.commit_all();
            self.pulled += n as u64;
        }
    }

    /// The media time of input position `pos`.
    fn media(&self, pos: f64) -> Option<f64> {
        let &(at, pts) = self.anchors.iter().rev().find(|(at, _)| *at as f64 <= pos).or(self.anchors.front())?;
        Some(pts + (pos - at as f64) / self.rate)
    }

    /// Renders `n` frames into `mix`.
    fn step(&mut self, n: usize, speed: f64) -> Step {
        let stretch = (speed - 1.0).abs() > 1e-6;
        match self.mode {
            Mode::Plain if stretch => self.prime(speed),
            Mode::Warmup { .. } if !stretch => self.mode = Mode::Plain,
            Mode::Stretch if !stretch => self.mode = Mode::Settle { until: self.made + self.out_latency },
            Mode::Settle { .. } if stretch => self.mode = Mode::Stretch,
            _ => {}
        }
        if self.mode == Mode::Plain { self.step_plain(n) } else { self.step_stretch(n, speed) }
    }

    fn step_plain(&mut self, n: usize) -> Step {
        let ch = self.channels;
        self.pull(self.read + n as u64);
        let real = (self.window.end - self.read).min(n as u64);
        self.window.copy(self.read, self.read + real, &mut self.mix[..real as usize * ch]);
        let from = self.read;
        self.read += real;
        Step { real: real as usize, from: from as f64, to: self.read as f64 }
    }

    /// Starts the stretcher so that its output, `out_latency` frames from now, carries on
    /// from where plain playback will be then, and renders ahead far enough to choose the
    /// crossfade's nudge. Stays plain if not enough is queued yet.
    fn prime(&mut self, speed: f64) {
        let ch = self.channels;
        let target = self.read + self.out_latency + self.in_latency;
        let ahead = self.out_latency as usize + self.align + self.matching;
        self.pull(target + (ahead as f64 * speed).ceil() as u64 + 1);
        if self.window.end < target + (ahead as f64 * speed).ceil() as u64 + 1 {
            return;
        }
        let from = target.saturating_sub(self.preroll).max(self.window.start);
        let len = (target - from) as usize;
        self.window.copy(from, target, &mut self.input[..len * ch]);
        self.stretcher.reset();
        self.stretcher.seek(&self.input[..len * ch], speed);
        self.feed = target;
        self.frac = 0.0;
        self.out = 0;
        self.made = 0;
        self.pending.clear();
        self.history.clear();
        self.history.push_back((0, (target - self.in_latency) as f64));
        if self.render(ahead, speed) < ahead {
            // Can't happen, as the input was checked; play safe and stay plain.
            return;
        }
        // Plain sound `out_latency` frames from now is compared with the stretched output
        // from that point on, slid by up to `align`. The output before the chosen point is
        // skipped (it's never heard: plain sound plays over it).
        let (lo, m) = (self.out_latency as usize, self.matching);
        let at = self.read + lo as u64;
        self.window.copy(at, at + m as u64, &mut self.fixed);
        self.sliding.copy_from_slice(&self.pending[lo * ch..(lo + self.align + m) * ch]);
        let nudge = best_match(&self.fixed, &self.sliding, ch);
        self.pending.drain(..nudge * ch);
        self.out = nudge as u64;
        self.mode = Mode::Warmup { xfade: (lo + nudge) as u64 };
    }

    /// Runs the stretcher at speed `s` for up to `frames` more output frames, into
    /// `pending`. Returns how many it made, fewer if the input ran out.
    fn render(&mut self, frames: usize, s: f64) -> usize {
        let ch = self.channels;
        let mut made = 0;
        while made < frames {
            let n = (frames - made).min(CHUNK);
            self.pull(self.feed + (self.frac + n as f64 * s) as u64 + 1);
            let available = (self.window.end - self.feed) as f64;
            let n = n.min(((available - self.frac) / s).floor().max(0.0) as usize);
            if n == 0 {
                break;
            }
            let want = self.frac + n as f64 * s;
            let n_in = (want.floor() as usize).min(available as usize);
            self.frac = want - n_in as f64;
            self.window.copy(self.feed, self.feed + n_in as u64, &mut self.input[..n_in * ch]);
            self.stretcher.process(&self.input[..n_in * ch], &mut self.stretched[..n * ch]);
            self.pending.extend_from_slice(&self.stretched[..n * ch]);
            self.feed += n_in as u64;
            self.made += n as u64;
            made += n;
            if self.history.len() == HISTORY {
                self.history.pop_front();
            }
            self.history.push_back((self.made, (self.feed - self.in_latency) as f64));
        }
        made
    }

    fn step_stretch(&mut self, n: usize, speed: f64) -> Step {
        let ch = self.channels;
        let s = if matches!(self.mode, Mode::Settle { .. } | Mode::Unwind { .. }) { 1.0 } else { speed };
        let have = self.pending.len() / ch;
        if have < n {
            self.render(n - have, s);
        }
        let n = n.min(self.pending.len() / ch);
        if n == 0 {
            return NOTHING;
        }
        self.stretched[..n * ch].copy_from_slice(&self.pending[..n * ch]);
        self.pending.drain(..n * ch);
        let out0 = self.out;
        self.out += n as u64;
        let lag = self.out_latency as f64;
        let (s0, s1) = (self.processed(out0 as f64 - lag), self.processed(self.out as f64 - lag));
        match self.mode {
            Mode::Stretch | Mode::Settle { .. } => {
                self.mix[..n * ch].copy_from_slice(&self.stretched[..n * ch]);
                if let Mode::Settle { until } = self.mode
                    && self.out >= until
                {
                    self.unwind();
                }
                Step { real: n, from: s0, to: s1 }
            }
            Mode::Warmup { xfade } => {
                let step = self.blend(n, out0, xfade, false, s0, s1);
                if self.out >= xfade + self.xfade {
                    self.mode = Mode::Stretch;
                }
                step
            }
            Mode::Unwind { from } => {
                let step = self.blend(n, out0, from, true, s0, s1);
                if self.out >= from + self.xfade {
                    self.mode = Mode::Plain;
                }
                step
            }
            Mode::Plain => unreachable!(),
        }
    }

    /// Starts fading back to plain sound. The output being played was all made at 1x, so
    /// it lines up with the input at a fixed distance; plain reading starts there, nudged
    /// to where it best matches the stretched output coming up.
    fn unwind(&mut self) {
        let ch = self.channels;
        let lag = self.out_latency as f64;
        let mut read = self.processed(self.out as f64 - lag).round() as u64;
        let (m, half) = (self.matching, (self.align / 2) as u64);
        let have = self.pending.len() / ch;
        if have < m {
            self.render(m - have, 1.0);
        }
        let from = read.saturating_sub(half);
        let to = from + (self.align + m) as u64;
        self.pull(to);
        if self.pending.len() / ch >= m && from >= self.window.start && to <= self.window.end {
            self.fixed.copy_from_slice(&self.pending[..m * ch]);
            self.window.copy(from, to, &mut self.sliding);
            read = from + best_match(&self.fixed, &self.sliding, ch) as u64;
        }
        self.read = read;
        self.mode = Mode::Unwind { from: self.out };
    }

    /// Crossfades plain sound (from `read`) with the stretched output, over `xfade` frames
    /// from stretcher output frame `start`: towards stretched, or back to plain if `back`.
    /// The positions reported are blended the same way, so the clock doesn't jump.
    fn blend(&mut self, n: usize, out0: u64, start: u64, back: bool, s0: f64, s1: f64) -> Step {
        let ch = self.channels;
        let plain = (self.window.end - self.read).min(n as u64) as usize;
        self.window.copy(self.read, self.read + plain as u64, &mut self.plain[..plain * ch]);
        self.plain[plain * ch..n * ch].fill(0.0);
        let weight = |o: u64| {
            let x = (o.saturating_sub(start) as f64 / self.xfade as f64).min(1.0);
            let w = if o < start { 0.0 } else { x };
            if back { 1.0 - w } else { w }
        };
        for k in 0..n {
            // Raised cosine: smooth at both ends.
            let w = (0.5 - 0.5 * (std::f64::consts::PI * weight(out0 + k as u64)).cos()) as f32;
            for c in 0..ch {
                let i = k * ch + c;
                self.mix[i] = self.plain[i] * (1.0 - w) + self.stretched[i] * w;
            }
        }
        let (w0, w1) = (weight(out0), weight(out0 + n as u64));
        let r0 = self.read as f64;
        self.read += plain as u64;
        Step { real: n, from: r0 + (s0 - r0) * w0, to: (r0 + n as f64) + (s1 - r0 - n as f64) * w1 }
    }

    /// The stretcher's processing position (an input frame) when it had made `out` output
    /// frames, interpolated from its history.
    fn processed(&self, out: f64) -> f64 {
        let h = &self.history;
        let slope = |a: (u64, f64), b: (u64, f64)| if b.0 > a.0 { (b.1 - a.1) / (b.0 - a.0) as f64 } else { 1.0 };
        let i = h.partition_point(|&(o, _)| (o as f64) < out);
        let (a, b) = match i {
            0 => (h[0], h.get(1).copied().unwrap_or((h[0].0 + 1, h[0].1 + 1.0))),
            i if i == h.len() => (h[i.saturating_sub(2)], h[i - 1]),
            i => (h[i - 1], h[i]),
        };
        a.1 + (out - a.0 as f64) * slope(a, b)
    }
}

/// Where `fixed` best matches a stretch of `sliding` (interleaved frames of `channels`):
/// the offset in frames with the highest correlation, normalised by the slid part's level
/// so a loud spot doesn't win just for being loud.
fn best_match(fixed: &[f32], sliding: &[f32], channels: usize) -> usize {
    let n = fixed.len();
    let shifts = (sliding.len() - n) / channels;
    let mut energy: f64 = sliding[..n].iter().map(|&x| (x * x) as f64).sum();
    let (mut best, mut best_score) = (0, f64::NEG_INFINITY);
    for d in 0..=shifts {
        let part = &sliding[d * channels..d * channels + n];
        if d > 0 {
            let (gone, new) = (&sliding[(d - 1) * channels..d * channels], &part[n - channels..]);
            let power = |v: &[f32]| v.iter().map(|&x| (x * x) as f64).sum::<f64>();
            energy += power(new) - power(gone);
        }
        let dot: f64 = fixed.iter().zip(part).map(|(&a, &b)| (a * b) as f64).sum();
        let score = dot / energy.max(1e-12).sqrt();
        if score > best_score {
            (best, best_score) = (d, score);
        }
    }
    best
}

#[cfg(test)]
mod tests;
