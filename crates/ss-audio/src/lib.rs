//! Sound output and the player's master clock.
//!
//! The player decodes audio itself (to interleaved f32 at [`Output::rate`] and
//! [`Output::channels`]) and [`push`](Output::push)es it here with its timestamps. This plays
//! it on the default output device, at any speed from 0.1x to 4x with the pitch kept, and
//! [`position`](Output::position) says which media time is coming out of the speakers now,
//! smoothly enough for the video to follow every frame.
//!
//! Threads: the decoder pushes (blocking while about [`Options::queue`] of sound is queued),
//! the device's callback renders, and a small supervisor thread reopens the device when it
//! goes away (and keeps the clock running meanwhile). Everything else may be called from
//! any thread: `Output` is `Send + Sync`, so share it in an `Arc`.

mod clock;
mod device;
mod dsp;
mod engine;
#[cfg(windows)]
mod exclusive;
mod feed;
mod stretch;

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::Result;

use feed::{Feeder, Place};

/// How the output starts. Everything but `queue` can be changed later.
#[derive(Clone, Debug)]
pub struct Options {
    /// 0 to 2; see [`Output::set_volume`].
    pub volume: f32,
    pub muted: bool,
    /// 0.1 to 4.
    pub speed: f64,
    /// Seconds; see [`Output::set_delay`].
    pub delay: f64,
    pub night: bool,
    /// How much sound (at 1x; more when faster) `push` lets queue up before it blocks.
    pub queue: Duration,
}

impl Default for Options {
    fn default() -> Self {
        Self { volume: 1.0, muted: false, speed: 1.0, delay: 0.0, night: false, queue: Duration::from_millis(750) }
    }
}

/// Which speakers the channels feed, as a `WAVEFORMATEXTENSIBLE` channel mask. Its bits
/// are the same as FFmpeg's `AV_CH_*` (front left 0x1, front right 0x2, centre 0x4, LFE
/// 0x8, back left/right 0x10/0x20, side left/right 0x200/0x400...), so it can go straight to
/// `av_channel_layout_from_mask`. Channels are interleaved in mask-bit order, as FFmpeg
/// produces them; on Linux they're reordered for ALSA here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub mask: u64,
    /// The system said so (Windows' mix format). Otherwise it's the usual layout for the
    /// channel count.
    pub from_device: bool,
}

/// What a bitstream carries, which Windows needs told: each has a format of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BitstreamKind {
    Ac3,
    Eac3,
    Dts,
    DtsHd,
    TrueHd,
}

/// IEC 61937 bursts, as the 16-bit PCM that carries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BitstreamFormat {
    pub kind: BitstreamKind,
    pub rate: u32,
    pub channels: u16,
}

/// What became of a [`push`](Output::push).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pushed {
    /// All of it is queued (less any overlap with what came before).
    Queued,
    /// [`flush`](Output::flush) was called meanwhile; the rest was dropped.
    Flushed,
}

/// Numbers for the player's stats readout.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    /// Times the sound ran out while playing and then resumed.
    pub underruns: u64,
    /// Seconds of media queued and not yet heard (excluding the device's own buffer).
    pub queued: f64,
    /// The device's output latency, in seconds.
    pub latency: f64,
    /// Times the device was reopened (unplugged, default changed...).
    pub reopens: u64,
}

/// State shared by the player's calls, the decoder, the audio callback and the supervisor.
pub(crate) struct Shared {
    epoch: Instant,
    rate: u32,
    channels: u16,
    /// Bumped by each `flush`.
    generation: AtomicU64,
    playing: AtomicBool,
    speed: AtomicU64,
    volume: AtomicU32,
    muted: AtomicBool,
    night: AtomicBool,
    delay: AtomicU64,
    underruns: AtomicU64,
    reopens: AtomicU64,
    latency_ns: AtomicI64,
    /// Frames the engine holds beyond what's playing.
    ahead: AtomicU64,
    clock: clock::Cell,
    /// The samples are IEC 61937 bursts, to go out bit for bit: no stretching, volume or
    /// night mode (muting sends silence).
    bitstream: bool,
    /// The device went away and won't be reopened (bitstreaming, which is exclusive).
    lost: AtomicBool,
}

impl Shared {
    fn new(rate: u32, channels: u16, o: &Options, bitstream: bool) -> Self {
        Self {
            epoch: Instant::now(),
            rate,
            channels,
            generation: AtomicU64::new(0),
            playing: AtomicBool::new(false),
            speed: AtomicU64::new(clamp_speed(o.speed).to_bits()),
            volume: AtomicU32::new(clamp_volume(o.volume).to_bits()),
            muted: AtomicBool::new(o.muted),
            night: AtomicBool::new(o.night),
            delay: AtomicU64::new(finite(o.delay).to_bits()),
            underruns: AtomicU64::new(0),
            reopens: AtomicU64::new(0),
            latency_ns: AtomicI64::new(0),
            ahead: AtomicU64::new(0),
            clock: clock::Cell::default(),
            bitstream,
            lost: AtomicBool::new(false),
        }
    }

    /// Nanoseconds since `epoch`: the timebase of the clock snapshots.
    fn now(&self) -> i64 {
        self.epoch.elapsed().as_nanos() as i64
    }

    fn speed(&self) -> f64 {
        if self.bitstream { 1.0 } else { f64::from_bits(self.speed.load(Ordering::Relaxed)) }
    }

    /// The amplitude to apply now.
    fn gain(&self) -> f32 {
        if self.muted.load(Ordering::Relaxed) {
            0.0
        } else {
            dsp::volume_gain(f32::from_bits(self.volume.load(Ordering::Relaxed)))
        }
    }
}

fn clamp_speed(s: f64) -> f64 {
    if s.is_finite() { s.clamp(0.1, 4.0) } else { 1.0 }
}

fn clamp_volume(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 2.0) } else { 1.0 }
}

fn finite(x: f64) -> f64 {
    if x.is_finite() { x } else { 0.0 }
}

/// The parts that don't need a device: everything the player and decoder call.
pub(crate) struct Core {
    shared: Arc<Shared>,
    feeder: Mutex<Feeder>,
    smoother: Mutex<clock::Smoother>,
    /// `Options::queue`, in frames at 1x.
    queue: usize,
}

/// How long a blocked `push` sleeps before looking for room again.
const PUSH_POLL: Duration = Duration::from_millis(3);
/// How long `Output`'s drop waits for its threads to stop before abandoning them: a sound
/// driver wedged mid-COM-call would otherwise hang whoever drops the output (possibly the
/// UI thread) with no CPU use at all.
const JOIN_TIMEOUT: Duration = Duration::from_secs(3);

impl Core {
    /// The shared state and push side, and the engine that renders what's pushed.
    fn new(
        rate: u32,
        channels: u16,
        o: &Options,
        map: Option<Vec<usize>>,
        bitstream: bool,
    ) -> Result<(Self, engine::Engine)> {
        let shared = Arc::new(Shared::new(rate, channels, o, bitstream));
        let queue = (o.queue.as_secs_f64().clamp(0.1, 10.0) * rate as f64) as usize;
        // Room for the queue at 4x, and a bit.
        let (feeder, samples, markers) = Feeder::new(channels as usize, rate, queue * 4 + rate as usize / 2);
        let engine = engine::Engine::new(shared.clone(), samples, markers, map)?;
        let core = Self { shared, feeder: Mutex::new(feeder), smoother: Mutex::new(clock::Smoother::default()), queue };
        Ok((core, engine))
    }

    fn push(&self, pts: f64, samples: &[f32]) -> Pushed {
        let ch = self.shared.channels as usize;
        let frames = samples.len() / ch;
        if frames == 0 {
            return Pushed::Queued;
        }
        let mut f = self.feeder.lock().unwrap();
        let generation = f.generation;
        let (mut anchor, mut silence, mut data) = match feed::place(f.next(), pts, frames, self.shared.rate as f64) {
            Place::Anchor => (true, 0, &samples[..frames * ch]),
            Place::Continue { silence, skip } => (false, silence, &samples[skip * ch..frames * ch]),
        };
        loop {
            if f.generation != generation {
                return Pushed::Flushed;
            }
            if anchor && f.anchor(pts) {
                anchor = false;
            }
            if !anchor {
                // Faster playback drains the queue faster, so let more queue up.
                let limit = (self.queue as f64 * self.shared.speed().max(1.0)) as usize;
                let (quiet, taken) = f.write(limit, silence, data);
                silence -= quiet;
                data = &data[taken * ch..];
                if silence == 0 && data.is_empty() {
                    return Pushed::Queued;
                }
            }
            // Full: wait without holding the lock, so `flush` can get in.
            drop(f);
            std::thread::sleep(PUSH_POLL);
            f = self.feeder.lock().unwrap();
        }
    }

    fn flush(&self) {
        let mut f = self.feeder.lock().unwrap();
        let generation = f.generation + 1;
        f.restart(generation);
        self.shared.generation.store(generation, Ordering::Release);
        self.smoother.lock().unwrap().reset();
    }

    fn position_at(&self, now: i64) -> Option<f64> {
        let generation = self.shared.generation.load(Ordering::Acquire);
        let snap = self.shared.clock.load();
        let p = self.smoother.lock().unwrap().position(snap, generation, now)?;
        Some(p + f64::from_bits(self.shared.delay.load(Ordering::Relaxed)))
    }

    fn stats(&self) -> Stats {
        let queued = self.feeder.lock().unwrap().queued() as u64 + self.shared.ahead.load(Ordering::Relaxed);
        Stats {
            underruns: self.shared.underruns.load(Ordering::Relaxed),
            queued: queued as f64 / self.shared.rate as f64,
            latency: self.shared.latency_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            reopens: self.shared.reopens.load(Ordering::Relaxed),
        }
    }
}

/// The supervisor's mailbox, its thread, and a signal sent when the thread has stopped
/// (so a wedged sound driver can't turn `Output`'s drop into an unbounded join).
/// `Receiver` isn't `Sync`; the `Mutex` is what keeps `Output: Sync`.
type Supervisor = (Sender<device::Event>, JoinHandle<()>, Mutex<std::sync::mpsc::Receiver<()>>);

/// Sound playing on the default output device. Dropping it stops the sound.
pub struct Output {
    core: Core,
    layout: Layout,
    device: Arc<Mutex<String>>,
    supervisor: Option<Supervisor>,
    bitstream: Option<BitstreamFormat>,
}

impl Output {
    /// Opens the default output device, paused. `Ok(None)` if there's no output device:
    /// the player should then run on the wall clock.
    pub fn open(opts: Options) -> Result<Option<Output>> {
        let Some(device::Opened { core, layout, name, supervisor }) = device::open_default(&opts)? else {
            return Ok(None);
        };
        Ok(Some(Output { core, layout, device: name, supervisor: Some(supervisor), bitstream: None }))
    }

    /// Opens the default device exclusively, to send IEC 61937 bursts to a receiver bit for
    /// bit (pushed as 16-bit values over 32768: `word as f32 / 32768.0`). Volume, speed and
    /// night mode don't apply; muting sends silence. Fails if the device doesn't take the
    /// format, or something else has it (and everywhere but Windows).
    pub fn open_bitstream(opts: Options, format: BitstreamFormat) -> Result<Output> {
        #[cfg(windows)]
        {
            let device::Opened { core, layout, name, supervisor } = exclusive::open(&opts, format)?;
            Ok(Output { core, layout, device: name, supervisor: Some(supervisor), bitstream: Some(format) })
        }
        #[cfg(not(windows))]
        {
            let _ = (opts, format);
            anyhow::bail!("bitstreaming is only on Windows for now")
        }
    }

    /// Whether the default device would take this bitstream format (asked without opening
    /// it, so while this or another output has it). Errs with why not.
    pub fn can_bitstream(format: BitstreamFormat) -> Result<()> {
        #[cfg(windows)]
        {
            exclusive::supported(format)
        }
        #[cfg(not(windows))]
        {
            let _ = format;
            anyhow::bail!("bitstreaming is only on Windows for now")
        }
    }

    /// Whether this is a bitstream, and its format.
    pub fn bitstream(&self) -> Option<BitstreamFormat> {
        self.bitstream
    }

    /// The device went away and isn't coming back to this output (only bitstreams, which
    /// hold the device exclusively, aren't reopened): open another. The clock carries on
    /// meanwhile.
    pub fn lost(&self) -> bool {
        self.core.shared.lost.load(Ordering::Relaxed)
    }

    /// The sample rate to decode to: the device's own (its shared-mode mix rate on Windows),
    /// so nothing resamples twice.
    pub fn rate(&self) -> u32 {
        self.core.shared.rate
    }

    /// The channel count to decode to.
    pub fn channels(&self) -> u16 {
        self.core.shared.channels
    }

    /// Which speakers those channels are; see [`Layout`].
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// The output device's name, for display. It changes if the device is replaced.
    pub fn device_name(&self) -> String {
        self.device.lock().unwrap().clone()
    }

    /// Queues interleaved samples (at `rate()` and `channels()`) whose first frame has media
    /// time `pts` seconds. Blocks while the queue is full, which paces the decoder; returns
    /// [`Pushed::Flushed`] early if [`flush`](Self::flush) is called meanwhile (which is also
    /// how to release a decoder blocked here while paused). Call from one thread at a time.
    ///
    /// Timestamps needn't be perfect: within 30 ms of where the last push ended counts as
    /// contiguous; a gap of up to 10 s is filled with silence, an overlap of up to 1 s is
    /// trimmed off this push, and bigger jumps restart the timeline at `pts` (the clock
    /// jumps with it when that sound plays).
    pub fn push(&self, pts: f64, samples: &[f32]) -> Pushed {
        self.core.push(pts, samples)
    }

    /// Drops everything queued, for a seek. [`position`](Self::position) is `None` until
    /// sound pushed after this is heard. Stop the decoder pushing pre-seek sound first:
    /// anything pushed after this call counts as post-seek.
    pub fn flush(&self) {
        self.core.flush()
    }

    pub fn set_playing(&self, playing: bool) {
        self.core.shared.playing.store(playing, Ordering::Relaxed);
    }

    /// 0 to 2. The amplitude is the square (so equal steps sound even): 1 is unity, 2 is
    /// +12 dB, with a limiter so the boost doesn't clip harshly.
    pub fn set_volume(&self, volume: f32) {
        self.core.shared.volume.store(clamp_volume(volume).to_bits(), Ordering::Relaxed);
    }

    pub fn set_muted(&self, muted: bool) {
        self.core.shared.muted.store(muted, Ordering::Relaxed);
    }

    /// Audio delay correction, in media seconds: positive makes the sound late relative to
    /// the picture (the clock reads `secs` ahead of what's heard, so the video runs that much
    /// ahead), negative makes it early.
    pub fn set_delay(&self, secs: f64) {
        self.core.shared.delay.store(finite(secs).to_bits(), Ordering::Relaxed);
    }

    /// 0.1 to 4, keeping the pitch. Takes effect within about 100 ms, smoothly.
    pub fn set_speed(&self, speed: f64) {
        self.core.shared.speed.store(clamp_speed(speed).to_bits(), Ordering::Relaxed);
    }

    /// Night mode: compresses the dynamic range (quiet dialogue up, explosions down).
    pub fn set_night(&self, night: bool) {
        self.core.shared.night.store(night, Ordering::Relaxed);
    }

    /// The media time, in seconds, of the sound coming out of the speakers now (plus the
    /// delay correction). Smooth and never going back while playing; holds still when
    /// paused or starved; `None` after a flush until new sound is heard.
    pub fn position(&self) -> Option<f64> {
        self.core.position_at(self.core.shared.now())
    }

    pub fn stats(&self) -> Stats {
        self.core.stats()
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Some((tx, thread, done)) = self.supervisor.take() {
            let _ = tx.send(device::Event::Stop);
            // Never hang the caller on a wedged sound driver: if the thread doesn't stop,
            // detach it (it keeps the device handle, but the app stays alive to say so).
            if done.lock().unwrap().recv_timeout(JOIN_TIMEOUT).is_err() {
                log::warn!("the audio thread is stuck in the sound driver; leaving it behind");
                std::mem::forget(thread);
            }
        }
    }
}
