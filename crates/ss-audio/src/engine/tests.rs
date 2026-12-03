//! The engine without a device: callbacks are simulated on a virtual clock (latency 0), so
//! each output frame's media time can be read back from the snapshot of its callback.

use std::sync::atomic::Ordering;
use std::time::Duration;

use super::*;
use crate::stretch::tests::{frequency, sine};
use crate::{Core, Options, Pushed};

const RATE: u32 = 48_000;

fn setup(channels: u16, queue_secs: f64) -> (Core, Engine) {
    setup_as(channels, queue_secs, false)
}

fn setup_as(channels: u16, queue_secs: f64, bitstream: bool) -> (Core, Engine) {
    let opts = Options { queue: Duration::from_secs_f64(queue_secs), ..Default::default() };
    let (core, engine) = Core::new(RATE, channels, &opts, None, bitstream).unwrap();
    core.shared.playing.store(true, Ordering::Relaxed);
    (core, engine)
}

/// Rendered output, and each callback's first frame and snapshot.
struct Run {
    channels: usize,
    out: Vec<f32>,
    snaps: Vec<(usize, Option<Snapshot>)>,
}

impl Run {
    fn new(channels: u16) -> Self {
        Self { channels: channels as usize, out: Vec::new(), snaps: Vec::new() }
    }

    fn frames(&self) -> usize {
        self.out.len() / self.channels
    }

    /// The virtual time of output frame `k`, in nanoseconds.
    fn time(k: usize) -> i64 {
        (k as f64 * 1e9 / RATE as f64).round() as i64
    }

    /// Renders `frames` in callbacks of varying size, as devices do.
    fn render(&mut self, e: &mut Engine, frames: usize) {
        let sizes = [480usize, 441, 512, 1024, 256, 960];
        let end = self.frames() + frames;
        let mut i = 0;
        while self.frames() < end {
            let n = sizes[i % sizes.len()].min(end - self.frames());
            i += 1;
            let k0 = self.frames();
            let mut buf = vec![0f32; n * self.channels];
            let before = e.shared.clock.load();
            e.fill(&mut buf, Self::time(k0), 0);
            let after = e.shared.clock.load();
            self.snaps.push((k0, if after != before { after } else { None }));
            self.out.extend_from_slice(&buf);
        }
    }

    /// The media time output frame `k` carries, from its callback's snapshot.
    fn media(&self, k: usize) -> Option<f64> {
        let i = self.snaps.partition_point(|&(k0, _)| k0 <= k).checked_sub(1)?;
        let (k0, snap) = self.snaps[i];
        let s = snap?;
        let m = s.media + s.slope * (k - k0) as f64 / RATE as f64;
        (m <= s.end + 1e-9).then_some(m)
    }
}

/// Short tone bursts (40 ms, 2 kHz, Hann-shaped) every half second, the first centred at
/// `first` seconds into the buffer.
fn bursts(length: f64, first: f64, channels: usize) -> (Vec<f32>, Vec<f64>) {
    let frames = (length * RATE as f64) as usize;
    let mut v = vec![0f32; frames * channels];
    let mut centres = Vec::new();
    let half = 0.02;
    let mut c = first;
    while c + half + 0.25 < length {
        let (a, b) = (((c - half) * RATE as f64) as usize, ((c + half) * RATE as f64) as usize);
        for i in a..b {
            let x = (i - a) as f64 / (b - a) as f64;
            let w = 0.5 - 0.5 * (std::f64::consts::TAU * x).cos();
            let s = (0.8 * w * (std::f64::consts::TAU * 2000.0 * i as f64 / RATE as f64).sin()) as f32;
            for ch in 0..channels {
                v[i * channels + ch] = s;
            }
        }
        centres.push(c);
        c += 1.0;
    }
    (v, centres)
}

/// The energy centroids of the bursts in channel 0, as output frame positions.
fn find_bursts(out: &[f32], channels: usize) -> Vec<f64> {
    let e: Vec<f64> = out.iter().step_by(channels).map(|s| (*s as f64).powi(2)).collect();
    // Bursts are 250 ms apart even at 4x, and the stretcher smears each over about a
    // block (120 ms): split on 50 ms of near-silence.
    let quiet = (0.05 * RATE as f64) as usize;
    let (mut found, mut sum, mut weighted, mut silent) = (Vec::new(), 0.0, 0.0, 0);
    for (i, &x) in e.iter().enumerate() {
        if x > 1e-5 {
            sum += x;
            weighted += x * i as f64;
            silent = 0;
        } else {
            silent += 1;
            if silent == quiet && sum > 0.0 {
                found.push((weighted / sum, sum));
                (sum, weighted) = (0.0, 0.0);
            }
        }
    }
    // The stretcher smears a little pre-echo ahead of a burst; on its own that's a faint
    // cluster, which isn't a burst.
    let loudest = found.iter().fold(0f64, |m, &(_, e)| m.max(e));
    found.into_iter().filter(|&(_, e)| e >= 0.1 * loudest).map(|(t, _)| t).collect()
}

/// Pushes `data` in 1024-frame packets from `pts`.
fn push_all(core: &Core, data: &[f32], channels: usize, pts: f64) {
    let packet = 1024 * channels;
    for (i, p) in data.chunks(packet).enumerate() {
        assert_eq!(core.push(pts + (i * 1024) as f64 / RATE as f64, p), Pushed::Queued);
    }
}

fn set_speed(core: &Core, speed: f64) {
    core.shared.speed.store(speed.to_bits(), Ordering::Relaxed);
}

#[test]
fn plain_playback_is_bit_exact_and_timed() {
    let (core, mut e) = setup(2, 2.0);
    let input = sine(440.0, RATE, 2, RATE as usize);
    push_all(&core, &input, 2, 10.0);
    let mut run = Run::new(2);
    run.render(&mut e, RATE as usize);
    assert_eq!(run.out, input);
    for k in [0, 1000, 30_000, 47_999] {
        let m = run.media(k).unwrap();
        assert!((m - (10.0 + k as f64 / RATE as f64)).abs() < 1e-9, "frame {k}: {m}");
    }
}

/// Bitstreamed bursts come out bit for bit as 16-bit samples, whatever the speed, volume
/// and night mode say, and the clock runs at 1x. Muting sends silence.
#[test]
fn bitstream_is_bit_exact_at_any_setting() {
    let (core, mut e) = setup_as(2, 2.0, true);
    set_speed(&core, 2.0);
    core.shared.volume.store(0.3f32.to_bits(), Ordering::Relaxed);
    core.shared.night.store(true, Ordering::Relaxed);
    // Every 16-bit value, as the player pushes them (v / 32768).
    let words: Vec<i16> = (0..RATE as usize).map(|i| (i as i64 * 7919 % 65_536 - 32_768) as i16).collect();
    let input: Vec<f32> = words.iter().map(|&w| w as f32 / 32_768.0).collect();
    push_all(&core, &input, 2, 3.0);
    let mut out = vec![0i16; words.len()];
    for (i, chunk) in out.chunks_mut(960).enumerate() {
        e.fill(chunk, Run::time(i * 480), 0);
    }
    assert_eq!(out, words);
    let s = core.shared.clock.load().unwrap();
    assert!((s.slope - 1.0).abs() < 1e-9, "slope {}", s.slope);

    core.shared.muted.store(true, Ordering::Relaxed);
    push_all(&core, &input, 2, 3.5);
    let mut out = vec![1i16; 960];
    e.fill(&mut out, Run::time(RATE as usize), 0);
    assert!(out.iter().all(|&w| w == 0));
}

/// The heart of A/V sync at other speeds: a burst's sound comes out exactly when the clock
/// says that burst's media time is playing.
#[test]
fn clock_matches_the_sound_at_any_speed() {
    let (input, centres) = bursts(8.0, 0.5, 2);
    for speed in [0.1, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0] {
        let (core, mut e) = setup(2, 10.0);
        set_speed(&core, speed);
        push_all(&core, &input, 2, 100.0);
        let mut run = Run::new(2);
        run.render(&mut e, (8.0 / speed * RATE as f64) as usize);
        let found = find_bursts(&run.out, 2);
        assert!(found.len() + 2 >= centres.len(), "speed {speed}: {} of {} bursts", found.len(), centres.len());
        let mut worst = 0f64;
        for k in &found {
            let m = run.media(*k as usize).unwrap() - 100.0;
            let nearest = centres.iter().map(|c| (c - m).abs()).fold(f64::MAX, f64::min);
            worst = worst.max(nearest);
        }
        eprintln!("speed {speed}: worst burst offset {:.2} ms of media", worst * 1000.0);
        // Up to 2x a burst is heard within a few ms of its time. At 4x the stretcher hops
        // a whole block (120 ms of input) per 30 ms of output, so a click lands somewhere in
        // its block: up to about 60 ms of output early, though the clock doesn't drift.
        let allowed = if speed <= 2.0 { 0.008 } else { 0.06 * speed };
        assert!(worst < allowed, "speed {speed}: a burst is {:.1} ms off the clock", worst * 1000.0);
    }
}

#[test]
fn speed_changes_stay_in_sync() {
    // The schedule below plays about 8.9 s of media; the queue holds up to 10 s.
    let (input, centres) = bursts(9.5, 0.5, 2);
    let (core, mut e) = setup(2, 10.0);
    push_all(&core, &input, 2, 0.0);
    let mut run = Run::new(2);
    for (speed, secs) in [(1.0, 1.3), (1.5, 1.6), (0.75, 1.4), (1.0, 1.1), (2.0, 1.0), (1.0, 1.0)] {
        set_speed(&core, speed);
        run.render(&mut e, (secs * RATE as f64) as usize);
    }
    let mut worst = 0f64;
    for k in find_bursts(&run.out, 2) {
        let m = run.media(k as usize).unwrap();
        let nearest = centres.iter().map(|c| (c - m).abs()).fold(f64::MAX, f64::min);
        worst = worst.max(nearest);
        assert!(nearest < 0.012, "burst at output {:.3} s is {:.1} ms off", k / RATE as f64, nearest * 1000.0);
    }
    eprintln!("worst burst offset with speed changes {:.2} ms", worst * 1000.0);
    // Between callbacks the clock moves at a sane rate: never back, never leaping.
    let mut prev: Option<(usize, f64)> = None;
    for &(k0, s) in &run.snaps {
        let Some(s) = s else { continue };
        if let Some((pk, pm)) = prev {
            let rate = (s.media - pm) / ((k0 - pk) as f64 / RATE as f64);
            // A crossfade's nudge (up to 10 ms of output, so 20 ms of media at 2x, over the
            // 20 ms fade) moves it a little faster or slower than the speed for a moment.
            assert!((0.4..=3.1).contains(&rate), "clock rate {rate} at {:.3} s", k0 as f64 / RATE as f64);
        }
        prev = Some((k0, s.media));
    }
}

#[test]
fn no_dropouts_when_the_speed_changes() {
    let input = sine(440.0, RATE, 2, RATE as usize * 10);
    let (core, mut e) = setup(2, 12.0);
    push_all(&core, &input, 2, 0.0);
    let mut run = Run::new(2);
    for (speed, secs) in [(1.0, 0.7), (1.5, 0.8), (1.0, 0.6), (0.5, 0.9), (4.0, 0.5), (1.0, 0.5)] {
        set_speed(&core, speed);
        run.render(&mut e, (secs * RATE as f64) as usize);
    }
    // Over every 5 ms the level stays near the sine's (RMS 0.354).
    let w = (0.005 * RATE as f64) as usize;
    let left: Vec<f32> = run.out.iter().step_by(2).copied().collect();
    for (i, win) in left.chunks_exact(w).enumerate() {
        let rms = (win.iter().map(|s| s * s).sum::<f32>() / w as f32).sqrt();
        assert!((0.2..0.55).contains(&rms), "level {rms} at {:.3} s", (i * w) as f64 / RATE as f64);
    }
    // And the pitch holds at 0.5x.
    let start = ((0.7 + 0.8 + 0.6 + 0.3) * RATE as f64) as usize;
    let f = frequency(&run.out[start * 2..(start + RATE as usize / 2) * 2], 2, 0, RATE);
    assert!((f - 440.0).abs() < 2.0, "{f} Hz at 0.5x");
}

#[test]
fn gaps_become_silence_and_overlaps_are_trimmed() {
    let (core, mut e) = setup(1, 5.0);
    let half = RATE as usize / 2;
    // 0..0.5, then 1.0..1.5 (a half-second gap), then 1.4..1.9 overlapping by 0.1 s.
    assert_eq!(core.push(0.0, &vec![1.0; half]), Pushed::Queued);
    assert_eq!(core.push(1.0, &vec![0.5; half]), Pushed::Queued);
    assert_eq!(core.push(1.4, &vec![0.25; half]), Pushed::Queued);
    let mut run = Run::new(1);
    run.render(&mut e, RATE as usize * 2);
    let at = |t: f64| run.out[(t * RATE as f64) as usize];
    assert_eq!((at(0.25), at(0.75), at(1.25), at(1.55), at(1.85)), (1.0, 0.0, 0.5, 0.25, 0.25));
    // The overlap's first 0.1 s went, so it ends at 1.9 as stamped.
    assert_eq!(at(1.95), 0.0);
    for t in [0.25, 0.75, 1.25, 1.75] {
        let m = run.media((t * RATE as f64) as usize).unwrap();
        assert!((m - t).abs() < 1e-6, "{t}: {m}");
    }
}

#[test]
fn flush_drops_the_old_sound() {
    let (core, mut e) = setup(1, 5.0);
    assert_eq!(core.push(0.0, &vec![1.0; RATE as usize]), Pushed::Queued);
    let mut run = Run::new(1);
    run.render(&mut e, RATE as usize / 4);
    assert!(core.position_at(Run::time(run.frames())).is_some());
    core.flush();
    assert!(core.position_at(Run::time(run.frames())).is_none());
    assert_eq!(core.push(100.0, &vec![0.5; RATE as usize]), Pushed::Queued);
    let k = run.frames();
    run.render(&mut e, RATE as usize / 2);
    assert!(run.out[k..].iter().all(|&s| s == 0.5 || s == 0.0));
    let first = run.out[k..].iter().position(|&s| s == 0.5).unwrap() + k;
    assert!((run.media(first).unwrap() - 100.0).abs() < 1e-9);
    assert!(core.position_at(Run::time(first) - 1_000_000).is_none());
    let p = core.position_at(Run::time(first + 4800)).unwrap();
    assert!((p - 100.1).abs() < 1e-6, "{p}");
}

#[test]
fn flush_before_anything_new_is_pushed() {
    let (core, mut e) = setup(1, 5.0);
    assert_eq!(core.push(0.0, &vec![1.0; RATE as usize]), Pushed::Queued);
    core.flush();
    let mut run = Run::new(1);
    run.render(&mut e, 4800);
    assert!(run.out.iter().all(|&s| s == 0.0));
    assert_eq!(core.push(7.0, &vec![0.5; 4800]), Pushed::Queued);
    run.render(&mut e, 9600);
    assert!(run.out.iter().all(|&s| s == 0.0 || s == 0.5) && run.out.contains(&0.5));
}

#[test]
fn underruns_are_counted_once_sound_resumes() {
    let (core, mut e) = setup(1, 5.0);
    let mut run = Run::new(1);
    assert_eq!(core.push(0.0, &vec![0.5; 9600]), Pushed::Queued);
    run.render(&mut e, 19_200);
    // Ran dry, but that could be the end: not counted yet.
    assert_eq!(core.stats().underruns, 0);
    // The clock holds where the sound stopped.
    let held = core.position_at(Run::time(run.frames())).unwrap();
    assert!((held - 0.2).abs() < 1e-6, "{held}");
    assert_eq!(core.push(0.2, &vec![0.5; 9600]), Pushed::Queued);
    run.render(&mut e, 4800);
    assert_eq!(core.stats().underruns, 1);
    let p = core.position_at(Run::time(run.frames())).unwrap();
    assert!(p > held && p < 0.31, "{p}");
}

#[test]
fn pausing_holds_the_queue_and_the_clock() {
    let (core, mut e) = setup(1, 5.0);
    assert_eq!(core.push(0.0, &vec![0.5; RATE as usize]), Pushed::Queued);
    let mut run = Run::new(1);
    run.render(&mut e, 4800);
    core.shared.playing.store(false, Ordering::Relaxed);
    let queued = core.stats().queued;
    run.render(&mut e, 4800);
    assert!(run.out[4800..].iter().all(|&s| s == 0.0));
    assert_eq!(core.stats().queued, queued);
    let at = |k: usize| core.position_at(Run::time(k)).unwrap();
    assert!((at(9600) - 0.1).abs() < 1e-6 && (at(20_000) - 0.1).abs() < 1e-6);
    core.shared.playing.store(true, Ordering::Relaxed);
    run.render(&mut e, 4800);
    assert!(run.out[9600..].iter().all(|&s| s == 0.5));
    assert!((at(12_000) - 0.15).abs() < 1e-3, "{}", at(12_000));
}

#[test]
fn delay_shifts_the_clock() {
    let (core, mut e) = setup(1, 5.0);
    assert_eq!(core.push(1.0, &vec![0.5; RATE as usize]), Pushed::Queued);
    let mut run = Run::new(1);
    run.render(&mut e, 9600);
    let t = Run::time(4800);
    let base = core.position_at(t).unwrap();
    core.shared.delay.store(0.25f64.to_bits(), Ordering::Relaxed);
    assert!((core.position_at(t).unwrap() - base - 0.25).abs() < 1e-9);
    core.shared.delay.store((-0.1f64).to_bits(), Ordering::Relaxed);
    assert!((core.position_at(t).unwrap() - base + 0.1).abs() < 1e-6);
}

#[test]
fn push_blocks_when_full_and_flush_releases_it() {
    let (core, mut e) = setup(2, 0.2);
    let long = vec![0.1f32; RATE as usize * 2 * 2];
    std::thread::scope(|s| {
        let pusher = s.spawn(|| core.push(0.0, &long));
        std::thread::sleep(Duration::from_millis(100));
        assert!(!pusher.is_finished());
        // About the queue length is waiting.
        let q = core.stats().queued;
        assert!((0.15..=0.25).contains(&q), "{q}");
        core.flush();
        assert_eq!(pusher.join().unwrap(), Pushed::Flushed);
    });
    // Consuming makes room: a push longer than the queue completes while rendering.
    std::thread::scope(|s| {
        let pusher = s.spawn(|| core.push(5.0, &long));
        let mut run = Run::new(2);
        while !pusher.is_finished() {
            run.render(&mut e, 4800);
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(pusher.join().unwrap(), Pushed::Queued);
        assert!(run.out.contains(&0.1));
    });
}

#[test]
fn surround_survives_stretching() {
    let input = sine(440.0, RATE, 6, RATE as usize * 2);
    let (core, mut e) = setup(6, 5.0);
    set_speed(&core, 1.25);
    push_all(&core, &input, 6, 0.0);
    let mut run = Run::new(6);
    run.render(&mut e, RATE as usize);
    let tail = &run.out[RATE as usize / 2 * 6..];
    for c in 0..6 {
        let f = frequency(tail, 6, c, RATE);
        assert!((f - 440.0).abs() < 2.0, "channel {c}: {f} Hz");
    }
    assert!(run.out.iter().all(|s| s.is_finite()));
}
