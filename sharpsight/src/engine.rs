//! The video thread: takes each decoded picture, converts it to RGBA, runs the
//! enhancement chain (restore, then upscale) on the GPU, and hands the result to the
//! window. All of a frame's GPU work is on one CUDA stream, timed between stages with
//! CUDA events, so the panel's numbers are the GPU's own.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TryRecvError, TrySendError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use sharpsight_cuda::deblur::{Deblur, DeblurBuffers, Net as LumaNet, Step};
use sharpsight_cuda::hdr::{HdrLook, SdrToHdr};
use sharpsight_cuda::interp::{FramePixel, FrameRef, InBetween};
use sharpsight_cuda::kernels::{ColourStage, Colours, Kernels, Primaries, Target, Transfer, YuvMatrix, YuvPicture};
use sharpsight_cuda::oflow::Effort;
use sharpsight_cuda::shrink::{ShrinkBuffers, Shrinker};
use sharpsight_cuda::skin::{Skin, SkinBuffers};
use sharpsight_cuda::upscale::{Net, Upscale, UpscaleBuffers};
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, Event, Mem, PinnedBuffer, Stream};
use sharpsight_vfx::{FrameGen, FrameGenQuality, Image, Mode, Pixels, Sdk, SuperRes, TrueHdr};

use crate::deint::{Fields, Frame, Src};
use crate::interop::{SharedBuffer, Sharer};
use crate::settings::{DeintMode, Deinterlace, Enhance, Family, OutputSize, Supersample};
use crate::source::{DecodePath, Layout, Next, Picture, Planes, Source};

/// The GPU work on macOS, on Metal.
#[cfg(target_os = "macos")]
#[path = "engine_metal.rs"]
mod metal;

pub enum Command {
    Enhance(Enhance),
    /// The size the video is shown at, in physical pixels.
    Target(u32, u32),
    /// Show the original too (for the before/after wipe).
    Compare(bool),
    /// Continue from this time; frames after it carry `serial`. With `before`, the first
    /// frame sent is the last one made before that time (for stepping back, where the
    /// frame wanted may be one of several a picture's fields make, and film's frame times
    /// depend on where its cadence was picked up).
    Seek {
        secs: f64,
        serial: u64,
        before: Option<f64>,
    },
    Play(bool),
    /// While paused: make one more frame.
    Step,
    /// Look for black bars (reported in each frame's info).
    AutoCrop(bool),
    /// While paused: show the picture at `pts` again with the current settings (decoding
    /// it again if it's not the one held), as `serial`. Frames sent before are stale.
    Refresh {
        pts: f64,
        serial: u64,
    },
    /// Try loading NVIDIA's SDK again (it's just been set up).
    RetrySdk,
    /// What the display shows and how HDR's to be shown on it.
    Screen(Screen),
    Deinterlace(Deinterlace),
    /// Only this part of the picture (left, top, width, height, as fractions of it, the
    /// file's way up) goes on to be converted and enhanced; `None` for all of it.
    Region(Option<[f32; 4]>),
}

/// The display, and how HDR is shown on it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Screen {
    /// An HDR display to show HDR on: its peak and SDR white, nits.
    pub hdr: Option<(f32, f32)>,
    pub tone_map: bool,
    pub measure: bool,
    /// For SDR displays: the HDR brightness shown as white, nits.
    pub sdr_white: f32,
    /// Pictures it shows a second (its refresh rate), over the playing speed.
    pub refresh_hz: f64,
    /// The playing speed.
    pub speed: f64,
}

impl Default for Screen {
    fn default() -> Self {
        Self { hdr: None, tone_map: true, measure: true, sdr_white: 203.0, refresh_hz: 60.0, speed: 1.0 }
    }
}

impl Screen {
    /// What to convert to, for a picture of `colours`; `vsr` if it's going through VSR
    /// (8- or 10-bit only, so HDR goes as PQ, not scRGB).
    fn target(&self, colours: &Colours, vsr: bool) -> (Target, Encoding) {
        if colours.transfer.is_hdr()
            && let Some((peak, white)) = self.hdr
        {
            let t = |primaries, transfer| Target {
                primaries,
                transfer: Some(transfer),
                peak,
                sdr_white: white,
                tone_map: self.tone_map,
                ..Target::SDR
            };
            return if vsr {
                (t(Primaries::Bt2020, Transfer::Pq), Encoding::Pq)
            } else {
                (t(Primaries::Bt709, Transfer::Linear), Encoding::ScRgb)
            };
        }
        let t = Target {
            primaries: Primaries::Bt709,
            transfer: None,
            peak: self.sdr_white,
            sdr_white: self.sdr_white,
            tone_map: self.tone_map,
            ..Target::SDR
        };
        (t, if colours.transfer == Transfer::Srgb { Encoding::Srgb } else { Encoding::Gamma })
    }
}

/// Follows how bright an HDR video's scenes are: quickly up (so highlights aren't
/// clipped), slowly down (so it doesn't pump), and at once on a cut.
#[derive(Debug, Default)]
struct PeakMeter {
    /// PQ signal.
    peak: Option<f32>,
    average: f32,
}

impl PeakMeter {
    /// Takes a frame's largest block and average (PQ signals); returns the peak to use.
    fn update(&mut self, max: f32, average: f32) -> f32 {
        let cut = (average - self.average).abs() > 0.08;
        self.average = average;
        let p = match self.peak {
            Some(p) if !cut => p + (max - p) * if max > p { 0.3 } else { 0.04 },
            _ => max,
        };
        self.peak = Some(p);
        p
    }
}

/// What an RGBA picture's numbers mean.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Encoding {
    /// SDR: BT.709 with gamma 2.4, what an SDR display shows as it is.
    #[default]
    Gamma,
    /// SDR: BT.709 with sRGB's curve.
    Srgb,
    /// scRGB: linear BT.709, 1.0 being 80 nits (half floats only).
    ScRgb,
    /// HDR10: PQ, BT.2020.
    Pq,
}

/// How an RGB picture's pixels are kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pixel {
    #[default]
    Rgba8,
    /// 10 bits each of R (the low bits), G and B, and 2 of alpha, in 32: what VSR takes
    /// beside 8-bit.
    Rgb10a2,
    /// Half floats: deep video shown without VSR, and scRGB.
    RgbaF16,
}

impl Pixel {
    pub fn bytes(self) -> usize {
        if self == Pixel::RgbaF16 { 8 } else { 4 }
    }

    fn vfx(self) -> Pixels {
        match self {
            Pixel::Rgba8 => Pixels::Rgba8,
            Pixel::Rgb10a2 => Pixels::Rgb10A2,
            Pixel::RgbaF16 => Pixels::RgbaF16,
        }
    }
}

/// An RGBA picture in page-locked memory, ready to upload.
pub struct Rgba {
    pub width: u32,
    pub height: u32,
    pub pitch: usize,
    pub pixel: Pixel,
    pub encoding: Encoding,
    pub pixels: Store,
}

/// Where a frame's pixels are: in system memory, or in GPU memory the display shares.
pub enum Store {
    Host(PinnedBuffer),
    Shared(SharedBuffer),
    /// Metal's memory, which the CPU shares (macOS).
    #[cfg(target_os = "macos")]
    Metal(sharpsight_metal::Buffer),
}

impl Store {
    fn len(&self) -> usize {
        match self {
            Store::Host(b) => b.len(),
            Store::Shared(b) => b.len(),
            #[cfg(target_os = "macos")]
            Store::Metal(b) => b.len(),
        }
    }

    fn mem(&self, pitch: usize) -> Mem {
        match self {
            Store::Host(b) => b.mem(pitch),
            Store::Shared(b) => Mem::Device { ptr: b.ptr(), pitch },
            #[cfg(target_os = "macos")]
            Store::Metal(b) => Mem::Host { ptr: b.bytes().as_ptr().cast(), pitch },
        }
    }

    /// The bytes, if they're in system memory.
    pub fn host(&self) -> Option<&[u8]> {
        match self {
            Store::Host(b) => Some(b.bytes()),
            Store::Shared(_) => None,
            #[cfg(target_os = "macos")]
            Store::Metal(b) => Some(b.bytes()),
        }
    }
}

/// Memory a frame is delivered in; the window gives it back once it's uploaded.
#[derive(Default)]
pub struct Slot {
    pub enhanced: Option<Rgba>,
    pub source: Option<Rgba>,
}

/// GPU milliseconds per stage (None where a stage didn't run).
#[derive(Debug, Clone, Copy, Default)]
pub struct Stages {
    /// CPU time waiting for the decoder.
    pub decode: f32,
    /// Deinterlacing or inverse telecine (GPU work, timed with its waits).
    pub deint: Option<f32>,
    pub upload: Option<f32>,
    /// Shrinking first, for a picture shown well below its size.
    pub shrink: Option<f32>,
    /// Denoising (Sharpsight's network).
    pub denoise: Option<f32>,
    /// Motion deblur.
    pub deblur: Option<f32>,
    /// Skin texture.
    pub skin: Option<f32>,
    /// Steadying: finding the camera's motion (CPU time).
    pub steady: Option<f32>,
    pub convert: f32,
    pub restore: Option<f32>,
    pub upscale: Option<f32>,
    /// RTX HDR.
    pub hdr: Option<f32>,
    pub readback: f32,
    /// Frame generation, for all the in-betweens made after this frame (with their copies).
    pub framegen: Option<f32>,
}

impl Stages {
    pub fn gpu_total(&self) -> f32 {
        self.upload.unwrap_or(0.0)
            + self.shrink.unwrap_or(0.0)
            + self.deint.unwrap_or(0.0)
            + self.denoise.unwrap_or(0.0)
            + self.deblur.unwrap_or(0.0)
            + self.skin.unwrap_or(0.0)
            + self.convert
            + self.restore.unwrap_or(0.0)
            + self.upscale.unwrap_or(0.0)
            + self.hdr.unwrap_or(0.0)
            + self.readback
            + self.framegen.unwrap_or(0.0)
    }
}

/// What happened to a frame, for the panel.
#[derive(Debug, Clone)]
pub struct FrameInfo {
    pub stages: Stages,
    /// Frames passed over before this one, unenhanced, because they were already too late
    /// to show (the engine behind playback).
    pub skipped: u32,
    /// The picture's size, or its region's when only that's worked on.
    pub source_size: (u32, u32),
    /// The region worked on (as in [`Command::Region`], snapped to whole samples).
    pub region: Option<[f32; 4]>,
    pub output_size: (u32, u32),
    pub path: DecodePath,
    /// "4:2:0 8-bit BT.709 limited".
    pub format: String,
    /// What was done about fields: "480i, film: 3:2 pulldown taken out, 23.976p".
    pub fields: Option<Arc<str>>,
    /// Frames a second made, where that's not the video's (made from fields).
    pub rate: Option<f64>,
    /// "BT.2020 PQ (peak 1000 nits), shown as BT.709 SDR, tone mapped from 1000 to 203 nits".
    pub colour: String,
    /// How precisely it's carried to the display: "16-bit float", "8-bit, dithered".
    pub precision: String,
    /// HDR: the scene's measured brightness, nits.
    pub measured_peak: Option<f32>,
    /// HDR video, shown in HDR.
    pub hdr_out: bool,
    /// The video's HDR (PQ or HLG).
    pub hdr_source: bool,
    /// Why RTX HDR couldn't start.
    pub hdr_error: Option<String>,
    /// What the enhancement chain did, or why it didn't ("VSR Standard High", "VSR needs
    /// NVIDIA's SDK: run setup").
    pub chain: String,
    pub vsr_error: Option<String>,
    /// The enhancement chain was (re)built for this frame, which holds things up for a
    /// moment (loading VSR's models), so it's late through no fault of playback.
    pub rebuilt: bool,
    /// VSR changed the picture (so there's something to compare).
    pub enhanced: bool,
    /// Black bars found, when they're looked for.
    pub bars: Option<crate::crop::Bars>,
    /// Steadying: the crop window's offset from the middle (fractions of the picture's
    /// width and height) and its margin (each side).
    pub steady: Option<[f32; 3]>,
    /// With frame generation: pictures shown a second, as played.
    pub shown_rate: Option<f64>,
    /// What frame generation's doing, or why it isn't, when it's on.
    pub framegen: Option<String>,
    /// Auto's choice, when it's choosing.
    pub auto: Option<String>,
}

pub struct Output {
    pub pts: f64,
    pub serial: u64,
    /// Made after a seek or a refresh (the one to show at once, even paused).
    pub refresh: bool,
    pub slot: Slot,
    pub info: FrameInfo,
    /// An in-between made by frame generation (its info is the next real frame's).
    pub generated: bool,
    /// A real frame that's off the even grid frame generation shows on (24 fps at 60, say):
    /// not shown while playing, the in-betweens either side are.
    pub hidden: bool,
}

pub enum Event_ {
    Frame(Box<Output>),
    End { serial: u64 },
    Error(String),
}

pub use Event_ as EngineEvent;

/// Where playback is, from the window, so the engine can pass over frames already too late
/// to show rather than fall further behind (enhancing that takes longer than a frame lasts).
/// Unset (as for exporting), nothing's passed over.
#[derive(Default)]
pub struct Playhead(std::sync::Mutex<Option<(u64, f64, Instant)>>);

impl Playhead {
    /// Playing frames of `serial`, the clock at `pts`; or None, not playing.
    pub fn set(&self, at: Option<(u64, f64)>) {
        *self.0.lock().unwrap() = at.map(|(serial, pts)| (serial, pts, Instant::now()));
    }

    /// The clock now, if it's playing frames of `serial` and was heard of lately.
    fn now(&self, serial: u64, speed: f64) -> Option<f64> {
        let (s, pts, at) = (*self.0.lock().unwrap())?;
        let since = at.elapsed().as_secs_f64();
        (s == serial && since < 0.25).then_some(pts + since * speed)
    }
}

pub struct Handle {
    pub commands: std::sync::mpsc::Sender<Command>,
    pub events: Receiver<EngineEvent>,
    pub free: std::sync::mpsc::Sender<Slot>,
    pub playhead: Arc<Playhead>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Handle {
    pub fn send(&self, c: Command) {
        let _ = self.commands.send(c);
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // Closing the command channel ends the thread.
        let (tx, _) = std::sync::mpsc::channel();
        self.commands = tx;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

pub fn start(
    source: Box<dyn Source>,
    enhance: Enhance,
    target: Option<(u32, u32)>,
    share: Option<Arc<Sharer>>,
    wake: impl Fn() + Send + 'static,
) -> Handle {
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    let (ev_tx, ev_rx) = std::sync::mpsc::sync_channel(2);
    let (free_tx, free_rx) = std::sync::mpsc::channel();
    let playhead = Arc::new(Playhead::default());
    let heard = playhead.clone();
    let thread = std::thread::Builder::new()
        .name("video".into())
        .spawn(move || {
            let mut engine = Engine::new(source, enhance, target, cmd_rx, ev_tx.clone(), free_rx, Box::new(wake));
            engine.gpu.share = share;
            engine.playhead = heard;
            if let Err(e) = engine.run() {
                log::error!("video: {e:#}");
                let _ = ev_tx.send(EngineEvent::Error(format!("{e:#}")));
                (engine.wake)();
            }
        })
        .expect("starting the video thread");
    Handle { commands: cmd_tx, events: ev_rx, free: free_tx, playhead, thread: Some(thread) }
}

/// The most slots out at once: two queued, one shown, one being filled.
const SLOTS: usize = 5;
/// Most frames (and bytes of them) kept to step back through.
const BACK_FRAMES: usize = 120;
const BACK_BYTES: usize = 512 << 20;

struct Engine {
    source: Box<dyn Source>,
    enhance: Enhance,
    /// The size the video's shown at; nothing's made till it's known (so VSR's built once,
    /// at the right size).
    target: Option<(u32, u32)>,
    compare: bool,
    playing: bool,
    serial: u64,
    commands: Receiver<Command>,
    events: SyncSender<EngineEvent>,
    free: Receiver<Slot>,
    slots_out: usize,
    spare: Vec<Slot>,
    wake: Box<dyn Fn() + Send>,
    gpu: Gpu,
    deinterlace: Deinterlace,
    /// The field stage, once it's wanted.
    fields: Option<Fields>,
    /// Frames made from pictures already decoded, waiting their turn.
    pending: std::collections::VecDeque<(Frame, f32)>,
    /// The source has ended; what's pending is the last.
    source_ended: bool,
    fps: f64,
    /// The last frame, kept to show again with new settings while paused.
    last: Option<Frame>,
    /// A frame needs (re)processing: after a seek, or settings changed while paused.
    refresh: bool,
    /// Frames asked for while paused.
    steps: u32,
    /// Stepping back: the last frame made before this is the one sent, kept in `held`
    /// till a later one shows it's the last.
    show_before: Option<f64>,
    held: Option<(Frame, f32)>,
    /// Frames stepped back through, in order, in memory of ours: the run decoded up to
    /// the last frame stepped back to, so stepping on back is instant.
    back: VecDeque<Frame>,
    /// A frame's been shown from `back`: the source is elsewhere, and is sent back to
    /// just after this before anything more's decoded.
    resync: Option<f64>,
    /// After a resync, frames up to this are dropped.
    skip_through: Option<f64>,
    /// Looking for black bars, and when it last looked.
    bars: Option<crate::crop::Finder>,
    measured: Option<Instant>,
    ended: bool,
    /// Where playback is, to pass over frames too late to show.
    playhead: Arc<Playhead>,
    /// Frames passed over since the last one sent.
    skipped: u32,
    /// Nothing's passed over till then: after the chain's built, playback carries on from
    /// the frame held up by it (see `Player::tick`), not from the clock.
    no_skip_till: Option<Instant>,
    /// Whether the GPU's got much slower than it was.
    slowdown: Slowdown,
}

/// Watches for the GPU's work taking many times what it did on this video with these
/// settings, for seconds on end: once seen after switching away and back, with nothing
/// changed. Either something else is busy on the GPU (it shares its time), or the memory
/// the work's in was moved out of the GPU's while something else wanted it (which made
/// again is put back). The GPU's things are made again, once a video, and the log says
/// which it looks like.
struct Slowdown {
    /// Since the settings were last changed (or the chain rebuilt).
    since: Instant,
    /// The least a second's frames took, on average, since then (ms).
    best: Option<f32>,
    sum: f32,
    count: u32,
    window: Instant,
    /// Seconds on end it's been slow.
    slow_for: u32,
    /// The GPU's things were made again then, and how long frames had taken before.
    remade: Option<(Instant, f32)>,
    /// Made again already for this video (not again: if it didn't help, it won't).
    tried: bool,
}

impl Default for Slowdown {
    fn default() -> Self {
        let now = Instant::now();
        Self { since: now, best: None, sum: 0.0, count: 0, window: now, slow_for: 0, remade: None, tried: false }
    }
}

impl Slowdown {
    /// Starts again (settings changed, or the chain rebuilt), remembering what was tried.
    fn restart(&mut self) {
        let (remade, tried) = (self.remade, self.tried);
        *self = Self { remade, tried, ..Self::default() };
    }

    /// A frame took `ms` of the GPU, with `budget` ms for it, `now`. Whether to make the
    /// GPU's things again now.
    fn note(&mut self, ms: f32, budget: f32, now: Instant) -> bool {
        // Not straight after a change (models loading, clocks rising).
        if now.duration_since(self.since) < Duration::from_secs(2) {
            self.window = now;
            return false;
        }
        self.sum += ms;
        self.count += 1;
        if now.duration_since(self.window) < Duration::from_secs(1) {
            return false;
        }
        let mean = self.sum / self.count.max(1) as f32;
        (self.sum, self.count, self.window) = (0.0, 0, now);
        if let Some((_, before)) = self.remade.take() {
            if mean < before * 2.0 {
                log::warn!("the GPU's back to speed after its things were made again: {mean:.1} ms a frame");
            } else {
                log::warn!(
                    "still slow after the GPU's things were made again ({mean:.1} ms a frame, {before:.1} before):                      something else is likely busy on the GPU"
                );
            }
        }
        let best = *self.best.get_or_insert(mean);
        self.best = Some(best.min(mean));
        self.slow_for = if mean > best * 4.0 && mean > budget { self.slow_for + 1 } else { 0 };
        if self.slow_for == 3 {
            log::warn!(
                "the GPU's slowed down: {mean:.1} ms a frame for 3 s, {best:.1} earlier with the same settings                  ({budget:.1} ms a frame to keep up)"
            );
            if !self.tried {
                self.tried = true;
                self.remade = Some((now, best));
                return true;
            }
        }
        false
    }
}

enum Flow {
    Continue,
    Quit,
}

impl Engine {
    fn new(
        source: Box<dyn Source>,
        enhance: Enhance,
        target: Option<(u32, u32)>,
        commands: Receiver<Command>,
        events: SyncSender<EngineEvent>,
        free: Receiver<Slot>,
        wake: Box<dyn Fn() + Send>,
    ) -> Self {
        let fps = source.info().fps;
        Self {
            source,
            enhance,
            target,
            compare: false,
            playing: false,
            serial: 0,
            commands,
            events,
            free,
            slots_out: 0,
            spare: Vec::new(),
            wake,
            gpu: Gpu::default(),
            deinterlace: Deinterlace::default(),
            fields: None,
            pending: Default::default(),
            source_ended: false,
            fps,
            last: None,
            refresh: true,
            ended: false,
            steps: 0,
            show_before: None,
            held: None,
            back: VecDeque::new(),
            resync: None,
            skip_through: None,
            bars: None,
            measured: None,
            playhead: Arc::default(),
            skipped: 0,
            no_skip_till: None,
            slowdown: Slowdown::default(),
        }
    }

    fn command(&mut self, c: Command) -> Result<()> {
        log::debug!(
            "engine: {}",
            match &c {
                Command::Enhance(_) => "settings".to_string(),
                Command::Target(w, h) => format!("target {w}x{h}"),
                Command::Compare(c) => format!("compare {c}"),
                Command::Seek { secs, serial, before } => format!("seek {secs:.3} serial {serial} before {before:?}"),
                Command::Step => "step".to_string(),
                Command::AutoCrop(c) => format!("auto crop {c}"),
                Command::Region(r) => format!("region {r:?}"),
                Command::Play(p) => format!("play {p}"),
                Command::Refresh { pts, serial } =>
                    format!("refresh {pts:.3} serial {serial} (holding {:?})", self.last.as_ref().map(|f| f.pts)),
                Command::RetrySdk => "retry sdk".to_string(),
                Command::Screen(s) => format!("screen {s:?}"),
                Command::Deinterlace(d) => format!("deinterlace {d:?}"),
            }
        );
        match c {
            Command::Enhance(e) => {
                self.enhance = e;
                self.slowdown.restart();
            }
            Command::Target(w, h) => {
                self.target = Some((w, h));
                self.slowdown.restart();
            }
            Command::Compare(c) => {
                self.compare = c;
                self.slowdown.restart();
            }
            Command::Seek { secs, serial, before } => {
                self.serial = serial;
                self.last = None;
                if let Some(f) = self.gpu.state.as_mut().and_then(|s| s.frame_gen.as_mut()) {
                    f.at = None;
                }
                self.ended = false;
                self.steps = 0;
                self.forget_fields();
                self.show_before = before;
                self.held = None;
                self.resync = None;
                self.skip_through = None;
                if let Some(b) = before
                    && let Some(f) = self.kept_beside(b, -1)
                {
                    // Stepped back to a frame kept: no decoding.
                    self.show_before = None;
                    self.resync = Some(f.pts);
                    self.pending.push_back((f, 0.0));
                    self.gpu.meter = PeakMeter::default();
                    self.refresh = true;
                    return Ok(());
                }
                if before.is_none() {
                    self.back.clear();
                }
                // Looked at again straight away.
                self.measured = None;
                // From a little before, so the field stage has what's either side of the one
                // wanted (and film's cadence is picked up).
                let start = before.map_or(secs, |b| (b - (6.0 / self.fps.max(1.0)).max(0.2)).max(0.0));
                self.source.seek(start).context("seeking")?;
                self.gpu.meter = PeakMeter::default();
                // The first frame after it is shown even while paused.
                self.refresh = true;
            }
            Command::Play(p) => {
                self.playing = p;
                if p {
                    self.back.clear();
                }
                self.steps = 0;
            }
            Command::Step => self.steps += 1,
            Command::AutoCrop(on) => {
                self.bars = on.then(crate::crop::Finder::default);
                self.measured = None;
            }
            Command::Screen(s) => self.gpu.screen = s,
            Command::Region(r) => self.gpu.region = r,
            Command::Deinterlace(d) => {
                self.deinterlace = d;
                // Kept frames were made the old way.
                self.back.clear();
            }
            Command::RetrySdk => {
                if let Some(g) = &mut self.gpu.state {
                    g.sdk = Sdk::get().map_err(|e| format!("{e:#}"));
                    g.chain = None;
                }
            }
            Command::Refresh { pts, serial } => {
                self.serial = serial;
                if self.last.as_ref().is_some_and(|p| (p.pts - pts).abs() < 1e-3) {
                    self.refresh = true;
                } else {
                    // The held picture is a later one (decoded ahead before pausing), and
                    // so is anything decoded since.
                    self.last = None;
                    self.ended = false;
                    self.pending.clear();
                    self.held = None;
                    self.forget_fields();
                    self.source.seek(pts).context("seeking")?;
                    self.refresh = true;
                }
            }
        }
        Ok(())
    }

    /// Looks for black bars in `frame`, if it's time to.
    fn find_bars(&mut self, frame: &Frame) {
        let Some(finder) = &mut self.bars else { return };
        if self.measured.is_some_and(|t| t.elapsed() < Duration::from_millis(500)) {
            return;
        }
        self.measured = Some(Instant::now());
        let l = &frame.layout;
        let bytes = match crate::deint::read_luma(frame) {
            Ok(b) => b,
            Err(e) => {
                log::warn!("looking for black bars: {e:#}");
                return;
            }
        };
        let (w, b) = (l.width as usize, l.bytes as usize);
        let shift = if l.bytes == 2 { if l.msb_aligned { 8 } else { l.bits.saturating_sub(8) } } else { 0 };
        let get = |x: u32, y: u32| -> u8 {
            let i = (y as usize * w + x as usize) * b;
            if b == 1 { bytes[i] } else { (u16::from_le_bytes([bytes[i], bytes[i + 1]]) >> shift).min(255) as u8 }
        };
        let luma =
            crate::crop::Luma { width: l.width, height: l.height, get: &get, black: if l.full_range { 0 } else { 16 } };
        let m = crate::crop::measure(&luma);
        if finder.add(m) {
            log::debug!("black bars {:?} (measured {m:?})", finder.bars);
        }
    }

    /// After a seek: nothing decoded before it's wanted.
    fn forget_fields(&mut self) {
        self.pending.clear();
        self.source_ended = false;
        if let Some(f) = &mut self.fields {
            f.reset();
        }
    }

    /// Keeps `frame` (one decoded on the way to a frame stepped back to) in `back`, up to
    /// [`BACK_BYTES`].
    fn keep_back(&mut self, frame: &Frame) {
        if self.back.back().is_some_and(|b| b.pts >= frame.pts) {
            self.back.clear();
        }
        let Some(fields) = &mut self.fields else { return };
        match fields.keep(frame) {
            Ok(f) => self.back.push_back(f),
            Err(e) => {
                log::debug!("not keeping frames to step back through: {e:#}");
                return;
            }
        }
        let per = frame.bytes().max(1);
        let most = (BACK_BYTES / per).clamp(4, BACK_FRAMES);
        while self.back.len() > most {
            self.back.pop_front();
        }
    }

    /// The frame `by` (-1 or 1) from the one at `at` in `back`, if both are there (it's one
    /// unbroken run, so that's surely the one before or after).
    fn kept_beside(&self, at: f64, by: isize) -> Option<Frame> {
        let i = self.back.iter().position(|f| (f.pts - at).abs() <= 0.001)?;
        self.back.get(i.checked_add_signed(by)?).and_then(Frame::shared)
    }

    /// The frames to show for a decoded picture: itself, or what the field stage makes.
    fn ingest(&mut self, pic: Picture) -> Result<Vec<Frame>> {
        let wanted = self.deinterlace.mode != DeintMode::Off || self.fields.is_some();
        if wanted && self.fields.is_none() && self.gpu.failed.is_none() {
            // On a Mac, on Metal.
            #[cfg(target_os = "macos")]
            let made = Fields::new();
            #[cfg(not(target_os = "macos"))]
            let made = Cuda::get().and_then(Fields::new);
            match made {
                Ok(f) => self.fields = Some(f),
                Err(e) => {
                    log::warn!("deinterlacing unavailable: {e:#}");
                    self.deinterlace.mode = DeintMode::Off;
                }
            }
        }
        log::trace!("engine: picture {:.3} interlaced {}", pic.pts, pic.interlaced);
        match &mut self.fields {
            Some(f) => f.push(pic, &self.deinterlace, self.fps),
            None => Ok(vec![Frame::picture(pic)]),
        }
    }

    /// Handles waiting commands; with `block`, waits up to that long for one first.
    fn drain(&mut self, block: Option<Duration>) -> Result<Flow> {
        if let Some(t) = block {
            match self.commands.recv_timeout(t) {
                Ok(c) => self.command(c)?,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Ok(Flow::Quit),
            }
        }
        loop {
            match self.commands.try_recv() {
                Ok(c) => self.command(c)?,
                Err(TryRecvError::Empty) => return Ok(Flow::Continue),
                Err(TryRecvError::Disconnected) => return Ok(Flow::Quit),
            }
        }
    }

    fn run(&mut self) -> Result<()> {
        loop {
            while let Ok(s) = self.free.try_recv() {
                self.slots_out -= 1;
                self.spare.push(s);
            }
            let want_new = (self.playing || self.last.is_none() || self.steps > 0) && !self.ended;
            let redo = self.refresh && !self.playing && self.last.is_some();
            let screen = &self.gpu.screen;
            let most = MOST_BETWEEN_SMALL;
            let slots = SLOTS
                + 2 * (self.enhance.frame_gen.multiplier(self.fps, screen.refresh_hz, screen.speed, most) as usize - 1);
            if !want_new && !redo || self.slots_out >= slots || self.target.is_none() {
                crate::watch::engine(if want_new && self.slots_out >= slots {
                    crate::watch::Step::WaitingForSlots
                } else {
                    crate::watch::Step::Idle
                });
                if let Flow::Quit = self.drain(Some(Duration::from_millis(20)))? {
                    return Ok(());
                }
                continue;
            }
            let target = self.target.expect("checked");
            let is_refresh = self.refresh;
            let (mut frame, mut decode_ms) = if redo && !want_new {
                (self.last.take().expect("checked"), 0.0)
            } else if let Some(f) = self.pending.pop_front() {
                f
            } else if self.source_ended && self.held.is_some() {
                // Stepping back to the very last frame.
                self.show_before = None;
                self.held.take().expect("checked")
            } else if self.source_ended {
                self.source_ended = false;
                self.ended = true;
                self.send(EngineEvent::End { serial: self.serial })?;
                continue;
            } else if let Some(f) = self.resync.and_then(|at| self.kept_beside(at, 1)) {
                // Stepping forward through what's kept.
                self.resync = Some(f.pts);
                (f, 0.0)
            } else if let Some(at) = self.resync.take() {
                // Back to where the frame shown from `back` was, to go on from it.
                self.forget_fields();
                self.source.seek((at - (6.0 / self.fps.max(1.0)).max(0.2)).max(0.0)).context("seeking")?;
                self.skip_through = Some(at);
                continue;
            } else {
                let t = Instant::now();
                crate::watch::engine(crate::watch::Step::Decoding);
                match self.source.next().context("decoding")? {
                    Next::Picture(p) => {
                        let decode_ms = t.elapsed().as_secs_f32() * 1000.0;
                        let frames = self.ingest(p)?;
                        for (i, f) in frames.into_iter().enumerate() {
                            self.pending.push_back((f, if i == 0 { decode_ms } else { 0.0 }));
                        }
                        continue;
                    }
                    Next::Wait => {
                        crate::watch::engine(crate::watch::Step::WaitingForCommands);
                        if let Flow::Quit = self.drain(None)? {
                            return Ok(());
                        }
                        continue;
                    }
                    Next::End => {
                        // What the field stage holds is the last.
                        if let Some(f) = &mut self.fields {
                            self.pending.extend(f.flush()?.into_iter().map(|f| (f, 0.0)));
                        }
                        self.source_ended = true;
                        continue;
                    }
                }
            };
            if let Some(through) = self.skip_through {
                if frame.pts <= through + 0.001 {
                    continue;
                }
                self.skip_through = None;
            }
            if let Some(before) = self.show_before {
                if frame.pts < before - 0.001 {
                    log::trace!("engine: frame {:.3} is before {before:.3}", frame.pts);
                    self.keep_back(&frame);
                    self.held = Some((frame, decode_ms));
                    continue;
                }
                self.show_before = None;
                if let Some(h) = self.held.take() {
                    self.pending.push_front((frame, decode_ms));
                    (frame, decode_ms) = h;
                }
            }
            let frame_time = frame.rate.map_or(1.0 / self.fps.max(1.0), |r| 1.0 / r.max(1.0));
            if self.playing && !is_refresh && self.no_skip_till.is_none_or(|t| Instant::now() >= t) {
                // More than a frame behind before it's even begun: by the time it's made,
                // a later one's due. Passed over unenhanced (decoding's cheap), so playback
                // drops a frame now and then instead of drifting from the sound.
                if let Some(now) = self.playhead.now(self.serial, self.gpu.screen.speed)
                    && now - frame.pts > frame_time
                {
                    log::trace!("engine: passing over {:.3}, {:.0} ms late", frame.pts, (now - frame.pts) * 1000.0);
                    self.skipped += 1;
                    self.last = Some(Frame { deint_ms: None, ..frame });
                    continue;
                }
            }
            log::trace!(
                "engine: frame {:.3} refresh {is_refresh} serial {} out {}",
                frame.pts,
                self.serial,
                self.slots_out
            );
            self.refresh = false;
            let slot = self.spare.pop().unwrap_or_default();
            let path = self.source.path();
            self.find_bars(&frame);
            let run = Run {
                compare: self.compare,
                decode_ms,
                path,
                playing: self.playing && !is_refresh,
                frame_time,
                after_skip: self.skipped > 0,
            };
            crate::watch::engine(crate::watch::Step::Enhancing);
            let (slot, mut info, between, hidden) =
                self.gpu.process(&frame, slot, &self.enhance, target, &run, &mut self.spare)?;
            info.bars = self.bars.as_ref().map(|b| b.bars);
            info.skipped = std::mem::take(&mut self.skipped);
            if info.rebuilt {
                self.no_skip_till = Some(Instant::now() + Duration::from_millis(500));
                self.slowdown.restart();
            }
            if run.playing {
                let ms = info.stages.gpu_total() - info.stages.framegen.unwrap_or(0.0);
                let budget = (frame_time / self.gpu.screen.speed.max(0.01)) as f32 * 1000.0;
                if self.slowdown.note(ms, budget, Instant::now())
                    && let Some(state) = self.gpu.state.take()
                {
                    match state.cuda.memory_info() {
                        Ok((free, total)) => log::warn!(
                            "making the GPU's things again; its memory: {} of {} MB free",
                            free >> 20,
                            total >> 20
                        ),
                        Err(e) => log::warn!("making the GPU's things again (its memory: {e:#})"),
                    }
                    drop(state);
                }
            }
            if let Some(p) = std::env::var_os("SHARPSIGHT_DUMP_LUMA") {
                crate::deint::dump_luma(&frame, std::path::Path::new(&p))?;
            }
            // All for the serial they were made for: a seek or refresh while they're sent
            // makes the rest stale too.
            let serial = self.serial;
            let pts = frame.pts;
            // Kept without its timing, so a refresh doesn't count it again. Kept before the
            // in-betweens go, so a refresh while they do finds it.
            self.last = Some(Frame { deint_ms: None, ..frame });
            if !self.playing && want_new {
                self.steps = self.steps.saturating_sub(1);
            }
            for (at, slot) in between {
                self.slots_out += 1;
                let info = info.clone();
                log::trace!("sending an in-between at {at:.4}");
                let out = Output { pts: at, serial, refresh: false, slot, info, generated: true, hidden: false };
                self.send(EngineEvent::Frame(Box::new(out)))?;
            }
            self.slots_out += 1;
            log::trace!("sending the frame at {pts:.4}{}", if hidden { ", hidden" } else { "" });
            let out = Output { pts, serial, refresh: is_refresh, slot, info, generated: false, hidden };
            self.send(EngineEvent::Frame(Box::new(out)))?;
            if let Flow::Quit = self.drain(None)? {
                return Ok(());
            }
        }
    }

    /// Sends to the window, handling commands while it's busy; a seek meanwhile drops the
    /// event (it's for before the seek).
    fn send(&mut self, mut ev: EngineEvent) -> Result<()> {
        crate::watch::engine(crate::watch::Step::Sending);
        let serial = self.serial;
        loop {
            match self.events.try_send(ev) {
                Ok(()) => {
                    (self.wake)();
                    return Ok(());
                }
                Err(TrySendError::Full(back)) => ev = back,
                Err(TrySendError::Disconnected(_)) => return Ok(()),
            }
            (self.wake)();
            if let Flow::Quit = self.drain(Some(Duration::from_millis(4)))? {
                return Ok(());
            }
            if self.serial != serial {
                if let EngineEvent::Frame(f) = ev {
                    self.spare.push(f.slot);
                    self.slots_out -= 1;
                }
                return Ok(());
            }
        }
    }
}

/// An RGB picture in GPU memory.
pub struct Plane {
    buf: DeviceBuffer,
    pitch: usize,
    width: u32,
    height: u32,
    pixel: Pixel,
}

impl Plane {
    pub fn new(cuda: &'static Cuda, width: u32, height: u32) -> Result<Self> {
        Self::with_pixel(cuda, width, height, Pixel::Rgba8)
    }

    pub fn with_pixel(cuda: &'static Cuda, width: u32, height: u32, pixel: Pixel) -> Result<Self> {
        let (buf, pitch) = DeviceBuffer::rows(cuda, width as usize * pixel.bytes(), height as usize)?;
        Ok(Self { buf, pitch, width, height, pixel })
    }

    /// As the detail recovery kernels take it (8- or 10-bit packing).
    pub fn packed(&self) -> sharpsight_cuda::kernels::Packed {
        sharpsight_cuda::kernels::Packed {
            ptr: self.buf.ptr(),
            pitch: self.pitch,
            width: self.width,
            height: self.height,
            ten_bit: self.pixel == Pixel::Rgb10a2,
        }
    }

    /// As the frame interpolation kernels take it.
    pub fn frame_ref(&self) -> FrameRef {
        FrameRef {
            ptr: self.buf.ptr(),
            pitch: self.pitch,
            width: self.width,
            height: self.height,
            pixel: match self.pixel {
                Pixel::Rgba8 => FramePixel::Rgba8,
                Pixel::Rgb10a2 => FramePixel::Rgb10a2,
                Pixel::RgbaF16 => FramePixel::RgbaF16,
            },
        }
    }

    pub fn view(&self, sdk: &'static Sdk) -> Result<Image> {
        // SAFETY: our buffer, `height` rows of `pitch` bytes; the effects using the view are
        // dropped before it (they're rebuilt together).
        unsafe { Image::view(sdk, self.buf.ptr(), self.width, self.height, self.pitch as u32, self.pixel.vfx()) }
    }

    /// Queues a copy of `other` (the same size and pixels) into this.
    pub fn copy_from(&self, other: &Plane, stream: &Stream) -> Result<()> {
        if (self.width, self.height, self.pixel) != (other.width, other.height, other.pixel) {
            anyhow::bail!("copying between planes of different sizes");
        }
        let copy = Copy2d {
            src: other.buf.mem(other.pitch),
            dst: self.buf.mem(self.pitch),
            row_bytes: self.width as usize * self.pixel.bytes(),
            rows: self.height as usize,
        };
        // SAFETY: both ours, the same size.
        unsafe { copy.enqueue(stream) }
    }
}

/// RTX HDR on one picture (`key`: the input's memory and size), into a 10-bit PQ plane.
struct TrueHdrPass {
    key: (u64, u32, u32),
    effect: TrueHdr,
    out: Plane,
}

/// The enhancement chain as built for one set of sizes and modes.
struct Chain {
    key: ChainKey,
    restore: Option<(SuperRes, Plane)>,
    upscale: Option<(SuperRes, Plane)>,
    /// Scratch for recovering detail after upscaling: the video's size, half-float RGBA.
    residual: Option<(DeviceBuffer, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ChainKey {
    source: (u32, u32),
    restore: bool,
    upscale: Option<(u32, u32)>,
}

#[derive(Default)]
struct Gpu {
    state: Option<GpuState>,
    /// Why the GPU can't be used at all.
    failed: Option<String>,
    screen: Screen,
    meter: PeakMeter,
    /// Frames go to the display in memory shared with it, while that works.
    share: Option<Arc<Sharer>>,
    auto: crate::auto::Auto,
    /// Auto's clock started.
    epoch: Option<Instant>,
    /// The part of the picture worked on (see [`Command::Region`]).
    region: Option<[f32; 4]>,
    /// On macOS, Metal's state instead of `state`.
    #[cfg(target_os = "macos")]
    metal: Option<metal::State>,
}

/// `region` (fractions) of a picture laid out as `l`, in whole samples: left, top, width,
/// height, on chroma's grid (so its siting is the same) and at least 64 by 64.
pub fn region_pixels(l: &Layout, region: [f32; 4]) -> (u32, u32, u32, u32) {
    let (sx, sy) = l.chroma_shift;
    let (ax, ay) = (1u32 << sx.max(1), 1u32 << sy.max(1));
    let snap = |v: f32, a: u32| ((v / a as f32).round().max(0.0) as u32) * a;
    let (fw, fh) = (l.width as f32, l.height as f32);
    let w = snap(region[2] * fw, ax).clamp(64.min(l.width / ax * ax), l.width / ax * ax);
    let h = snap(region[3] * fh, ay).clamp(64.min(l.height / ay * ay), l.height / ay * ay);
    let x = snap(region[0] * fw, ax).min((l.width - w) / ax * ax);
    let y = snap(region[1] * fh, ay).min((l.height - h) / ay * ay);
    (x, y, w, h)
}

/// Moves `ptrs` (planes laid out as `l`, `pitches` apart) to start at `(x, y)` (on chroma's grid).
fn offset_planes(l: &Layout, ptrs: &mut [u64], pitches: &[usize], x: u32, y: u32) {
    let (sx, sy) = l.chroma_shift;
    let b = l.bytes as u64;
    ptrs[0] += y as u64 * pitches[0] as u64 + x as u64 * b;
    let (cx, cy) = ((x >> sx) as u64, (y >> sy) as u64);
    let step = if l.interleaved { 2 * b } else { b };
    for i in 1..ptrs.len().min(pitches.len()) {
        ptrs[i] += cy * pitches[i] as u64 + cx * step;
    }
}

/// How many pictures to show for a gap of `gap` seconds between two frames (the frame and
/// its in-betweens) on a display of `hz`: as many as it has refreshes in the gap, but no
/// more than `most` (what the frame rate's average gets, which the slots are kept for).
/// Pictures made and shown for each of the video's frames, at most: up to 4K, and twice that
/// for pictures half the size or less (slow motion asks a lot of them: 0.1x of 60 fps 4K
/// fills 60 Hz with 10, an eighth of 24 fps with 20).
const MOST_BETWEEN: u32 = 10;
const MOST_BETWEEN_SMALL: u32 = 20;

fn most_between(w: u32, h: u32) -> u32 {
    if (w as u64) * (h as u64) > 2560 * 1440 { MOST_BETWEEN } else { MOST_BETWEEN_SMALL }
}

/// Where in the gap between frames at `b` and `b + gap` to make in-betweens (0 to 1), for
/// `rate` pictures a second of `fps` video, and whether the frame at the end's shown.
///
/// With a steady frame rate (`steady`) and a whole number for each frame: spread evenly
/// over each gap. Otherwise, on an even grid of `rate` a second, which the video's own
/// frames only sometimes fall on (24 fps at 60: one in two); those that don't aren't
/// shown, so the motion's even, with no 3:2 judder. With a variable frame rate that's so
/// even when they're whole (spread over a gap that's not the average, they'd fall between
/// refreshes). No more than `most` a gap: a longer one's on a grid of every second tick, or
/// third, and so on (each up two refreshes, or three), still even.
fn between_times(b: f64, gap: f64, rate: f64, fps: f64, steady: bool, most: u32) -> (Vec<f64>, bool) {
    if steady && crate::settings::whole_multiple(rate, fps) {
        let n = in_betweens(gap, rate, (rate / fps).round() as u32);
        return ((1..n).map(|k| k as f64 / n as f64).collect(), true);
    }
    let ticks = (gap * rate).floor().max(1.0);
    let tick = (ticks / f64::from(most.max(1))).ceil().max(1.0) / rate;
    // A grid point less than a fifth of a tick from a frame is the frame. Each point's
    // distances are worked out once, in ticks, so one's never both the frame and an
    // in-between beside it (nor neither), and the end of one gap is the start of the next.
    const NEAR: f64 = 0.2;
    let (from, to) = (b / tick, (b + gap) / tick);
    let mut ts = Vec::new();
    let mut shown = false;
    for m in (from.floor() as i64)..=(to.ceil() as i64) {
        let m = m as f64;
        let (after, before) = (m - from, to - m);
        if before.abs() < NEAR {
            shown = true;
        } else if after >= NEAR && before >= NEAR {
            ts.push((m * tick - b) / gap);
        }
    }
    (ts, shown)
}

/// A scene cut between two small pictures of luma (one byte a pixel): in-betweens across it
/// would be a smear of both scenes, so none are made.
fn is_cut(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let diff: u64 = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y) as u64).sum();
    diff as f64 / a.len() as f64 > CUT_DIFFERENCE
}

/// How different (the mean, of 255) two frames' luma is at a cut.
const CUT_DIFFERENCE: f64 = 28.0;
/// The small picture cuts are looked for in.
const CUT_W: u32 = 32;
const CUT_H: u32 = 18;

fn in_betweens(gap: f64, hz: f64, most: u32) -> u32 {
    // A little slack, so 59.94 fps doubles on a 120 Hz display.
    ((gap * hz * 1.002).floor() as u32).clamp(1, most.max(1))
}

/// A frame made ready to show, what was done to it, and in-betweens before it (with
/// their times).
/// And whether the frame's hidden (see [`Output::hidden`]).
type Processed = (Slot, FrameInfo, Vec<(f64, Slot)>, bool);

/// About the frame being processed, beyond the frame itself.
struct Run {
    compare: bool,
    decode_ms: f32,
    path: DecodePath,
    /// Playing on (not paused, nor redoing a frame): in-betweens are wanted.
    playing: bool,
    /// Seconds between the video's frames.
    frame_time: f64,
    /// Frames were passed over just before this one (so the gap to the last is longer).
    after_skip: bool,
}

/// What frame generation's for: size, pixel format, quality, and whether it's ours.
type FrameGenKey = (u32, u32, Pixel, FrameGenQuality, bool);

/// Who makes the in-betweens.
enum FrameMaker {
    Nvidia(FrameGen),
    Ours(InBetween),
}

/// Frame generation for one size, pixel format and quality, and the last two frames.
struct FrameGenPass {
    key: FrameGenKey,
    // Before the planes it has views of.
    maker: FrameMaker,
    previous: Plane,
    current: Plane,
    out: Plane,
    /// The time of the frame in `current`, if there's one.
    at: Option<f64>,
    /// The gaps between frames have differed from the average: a variable frame rate,
    /// whose in-betweens all go on an even grid.
    variable: bool,
}

/// Steadying shaky video: a small picture of each frame (made on the GPU, copied back), the
/// motion found in it, and the crop window's place for the frame it last ran on.
struct SteadyPass {
    size: (u32, u32),
    small: DeviceBuffer,
    host: PinnedBuffer,
    steady: crate::steady::Steady,
    last: Option<(f64, (f32, f32))>,
}

/// A small picture of each frame, for finding cuts: made on the GPU, copied back, and the
/// last frame's, to compare.
struct CutFinder {
    small: DeviceBuffer,
    host: PinnedBuffer,
    last: Option<Vec<u8>>,
    /// Cuts found while frame generation was on.
    cuts: u64,
}

/// Turns decoded pictures into RGBA in CUDA memory: uploading those decoded on the CPU,
/// then converting from YUV.
pub struct Converter {
    cuda: &'static Cuda,
    pub kernels: &'static Kernels,
    /// Host pictures' planes, uploaded.
    uploads: Vec<(DeviceBuffer, usize)>,
    pub rgba: Option<Plane>,
    /// Luma under each chroma sample, for chroma from luma.
    proxy: Option<DeviceBuffer>,
    frame: u32,
}

impl Converter {
    pub fn new(cuda: &'static Cuda) -> Result<Self> {
        Ok(Self { cuda, kernels: Kernels::get(cuda)?, uploads: Vec::new(), rgba: None, proxy: None, frame: 0 })
    }

    /// Queues the copy of a CPU-decoded picture's planes to the GPU, returning where its
    /// planes are on the GPU and whether it had to be copied. They (and the picture's own)
    /// must stay put until the stream's synced.
    pub fn upload(&mut self, pic: &Picture, stream: &Stream) -> Result<(Vec<u64>, Vec<usize>, bool)> {
        Ok(match &pic.planes {
            Planes::Cuda { ptrs, pitches } => (ptrs.clone(), pitches.clone(), false),
            Planes::Host { ptrs, pitches } => {
                let sizes = pic.layout.plane_sizes();
                if self.uploads.len() != sizes.len()
                    || self.uploads.iter().zip(&sizes).any(|((b, p), (rb, rows))| b.len() < p * rows || *p < *rb)
                {
                    self.uploads = sizes
                        .iter()
                        .map(|&(rb, rows)| DeviceBuffer::rows(self.cuda, rb, rows))
                        .collect::<Result<_>>()?;
                }
                for (i, (&(rb, rows), (buf, pitch))) in sizes.iter().zip(&self.uploads).enumerate() {
                    let copy = Copy2d {
                        src: Mem::Host { ptr: ptrs[i].cast(), pitch: pitches[i] },
                        dst: buf.mem(*pitch),
                        row_bytes: rb,
                        rows,
                    };
                    // SAFETY: the picture's plane (kept until the stream's synced) into our buffer.
                    unsafe { copy.enqueue(stream)? };
                }
                (
                    self.uploads.iter().map(|(b, _)| b.ptr()).collect(),
                    self.uploads.iter().map(|(_, p)| *p).collect(),
                    true,
                )
            }
        })
    }

    /// Queues the conversion of `pic`'s planes (at `ptrs`, from `upload`) into `self.rgba`,
    /// for `target`, as `pixel`. Returns true if that had to be made anew (a new size or
    /// kind of pixel).
    /// `pic`'s planes, at `ptrs` (from `upload`), as the kernels take them.
    pub fn picture(l: &Layout, ptrs: &[u64], pitches: &[usize]) -> YuvPicture {
        let l = *l;
        YuvPicture {
            planes: [ptrs[0], ptrs[1], ptrs.get(2).copied().unwrap_or(0)],
            pitches: [pitches[0], pitches[1], pitches.get(2).copied().unwrap_or(0)],
            width: l.width,
            height: l.height,
            bytes: l.bytes,
            bits: l.bits,
            msb_aligned: l.msb_aligned,
            chroma_shift: l.chroma_shift,
            interleaved: l.interleaved,
            matrix: l.matrix,
            full_range: l.full_range,
            chroma_location: l.chroma_location,
            colours: l.colours,
            proxy: 0,
        }
    }

    /// `colours` overrides the picture's (with a measured peak).
    #[allow(clippy::too_many_arguments)]
    pub fn convert(
        &mut self,
        l: &Layout,
        ptrs: &[u64],
        pitches: &[usize],
        stream: &Stream,
        target: &Target,
        pixel: Pixel,
        colours: Colours,
    ) -> Result<bool> {
        let l = *l;
        let (w, h) = (l.width, l.height);
        let fresh = self.rgba.as_ref().is_none_or(|p| (p.width, p.height, p.pixel) != (w, h, pixel));
        if fresh {
            self.rgba = Some(Plane::with_pixel(self.cuda, w, h, pixel)?);
        }
        let rgba = self.rgba.as_ref().expect("just made");
        let mut yuv = YuvPicture { colours, ..Self::picture(&l, ptrs, pitches) };
        if target.chroma_from_luma > 0.0 && l.chroma_shift != (0, 0) {
            let bytes = Kernels::proxy_bytes(&yuv);
            if self.proxy.as_ref().is_none_or(|b| b.len() < bytes) {
                self.proxy = Some(DeviceBuffer::new(self.cuda, bytes)?);
            }
            let proxy = self.proxy.as_ref().expect("just made").ptr();
            // SAFETY: the planes stay valid till the stream's synced; the buffer's ours, big
            // enough, and kept while the conversion after this on the stream reads it.
            unsafe { self.kernels.luma_proxy(stream, &yuv, proxy)? };
            yuv.proxy = proxy;
        }
        self.frame = self.frame.wrapping_add(1);
        // SAFETY: the picture's planes stay valid until the stream's synced; `rgba` is ours,
        // w x h at its depth.
        unsafe {
            let (out, pitch, k) = (rgba.buf.ptr(), rgba.pitch, self.kernels);
            match pixel {
                Pixel::RgbaF16 => k.yuv_to_rgbaf16(stream, &yuv, target, out, pitch)?,
                Pixel::Rgb10a2 => k.yuv_to_rgb10a2(stream, &yuv, target, out, pitch, self.frame)?,
                Pixel::Rgba8 => k.yuv_to_rgba8(stream, &yuv, target, out, pitch, self.frame)?,
            }
        }
        Ok(fresh)
    }
}

/// Skin texture on `yuv`'s luma, `strength` of it, into `bufs` (made for its size if they
/// aren't): the new luma plane, and its pitch.
fn skin_texture(
    cuda: &'static Cuda,
    bufs: &mut Option<SkinBuffers>,
    stream: &Stream,
    yuv: &YuvPicture,
    strength: f32,
) -> Result<(u64, usize)> {
    let skin = Skin::get(cuda)?;
    if !bufs.as_ref().is_some_and(|b| b.fits(yuv)) {
        // The old ones may still be in use.
        stream.sync()?;
        *bufs = None;
        *bufs = Some(SkinBuffers::new(cuda, yuv.width, yuv.height, yuv.bytes)?);
    }
    // SAFETY: the planes stay valid till the stream's synced, at the end of the frame; the
    // buffers are ours, made for this size, and only replaced after a sync.
    unsafe { skin.apply(stream, yuv, bufs.as_ref().expect("just made"), strength) }
}

/// Motion deblur or denoising (`net`) on `yuv`'s luma, `strength` of it, into `bufs` (made
/// for its size if they aren't, starting again): the new luma plane, and its pitch.
fn luma_net(
    cuda: &'static Cuda,
    net: LumaNet,
    bufs: &mut Option<DeblurBuffers>,
    stream: &Stream,
    yuv: &YuvPicture,
    strength: f32,
    mut step: Step,
) -> Result<(u64, usize)> {
    let deblur = Deblur::get(cuda, net)?;
    if !bufs.as_ref().is_some_and(|b| b.fits(net, yuv)) {
        stream.sync()?;
        *bufs = None;
        *bufs = Some(DeblurBuffers::new(cuda, net, yuv.width, yuv.height, yuv.bytes)?);
        step = Step::Restart;
    }
    // SAFETY: as skin_texture's; the frames kept are copies of ours.
    unsafe { deblur.apply(stream, yuv, bufs.as_mut().expect("just made"), strength, step) }
}

/// Sharpsight's own upscaler's memory and output (twice the size it last ran at).
struct OursPass {
    bufs: UpscaleBuffers,
    out: Plane,
    /// The time of the frame it last ran on.
    last: Option<f64>,
}

/// `src` upscaled by Sharpsight's own network into `pass`'s plane (made again for a new
/// size or packing), from this frame and the two before (`pts` a frame after the last
/// continues; anything else starts again); with `blend`, mixed into VSR's upscale.
#[allow(clippy::too_many_arguments)]
fn our_upscale(
    cuda: &'static Cuda,
    pass: &mut Option<OursPass>,
    stream: &Stream,
    net: Net,
    src: &Plane,
    blend: Option<(&sharpsight_cuda::kernels::Packed, f32)>,
    strength: f32,
    pts: f64,
    frame_time: f64,
) -> Result<()> {
    anyhow::ensure!(src.pixel != Pixel::RgbaF16, "the upscaler takes 8- or 10-bit pictures");
    let up = Upscale::get(cuda, net)?;
    let fits = pass.as_ref().is_some_and(|p| {
        p.bufs.fits(net, src.width, src.height) && p.out.pixel == src.pixel && p.out.width == src.width * 2
    });
    if !fits {
        stream.sync()?;
        *pass = None;
        *pass = Some(OursPass {
            bufs: UpscaleBuffers::new(cuda, net, src.width, src.height)?,
            out: Plane::with_pixel(cuda, src.width * 2, src.height * 2, src.pixel)?,
            last: None,
        });
    }
    let p = pass.as_mut().expect("just made");
    let step = match p.last {
        Some(t) if (t - pts).abs() < 1e-6 => Step::Same,
        Some(t) if pts > t && pts - t < 1.5 * frame_time => Step::Next,
        _ => Step::Restart,
    };
    p.last = Some(pts);
    // SAFETY: the planes and buffers are ours, the sizes given, and kept until the stream's
    // past this (they're only dropped after a sync).
    unsafe { up.apply(stream, &src.packed(), &p.out.packed(), blend, &mut p.bufs, strength, step) }
}

struct GpuState {
    cuda: &'static Cuda,
    sdk: Result<&'static Sdk, String>,
    stream: Arc<Stream>,
    events: [Event; 11],
    conv: Converter,
    /// The shrunk picture's planes, while it's shown well below its size; and if it couldn't
    /// be shrunk.
    shrink: Option<ShrinkBuffers>,
    shrink_failed: bool,
    /// Skin texture's memory, for the size it last ran at.
    skin: Option<SkinBuffers>,
    /// It couldn't run, so it's not tried again.
    skin_failed: bool,
    /// Denoising's memory (with the last frames' luma), for the size it last ran at; the
    /// time of the frame it last ran on; and if it couldn't run.
    denoise: Option<DeblurBuffers>,
    denoise_last: Option<f64>,
    denoise_failed: bool,
    /// Motion deblur's memory (with the last frames' luma), for the size it last ran at.
    deblur: Option<DeblurBuffers>,
    /// The time of the frame it last ran on.
    deblur_last: Option<f64>,
    deblur_failed: bool,
    /// Sharpsight's own upscaler, while it's chosen; and if it couldn't run.
    ours: Option<OursPass>,
    ours_failed: bool,
    /// Supersampling on Auto: the GPU ms a frame it's taken (an average), and the size
    /// shown when it was given up for taking too much.
    supersample_ms: f32,
    supersample_frames: u32,
    supersample_backoff: Option<(u32, u32)>,
    chain: Option<Chain>,
    chain_error: Option<String>,
    /// RTX HDR, after the chain, while it's wanted.
    true_hdr: Option<TrueHdrPass>,
    true_hdr_error: Option<String>,
    /// Sharpsight's SDR to HDR's output, while it's wanted, and frames made (for its noise).
    own_hdr: Option<Plane>,
    own_hdr_frames: u32,
    cuts: CutFinder,
    /// Steadying, while it's on.
    steady: Option<SteadyPass>,
    /// Where HDR brightness is measured: on the GPU, and copied back.
    measured: DeviceBuffer,
    measured_host: PinnedBuffer,
    /// `measured_host` holds the last frame's measurement (copied as that frame went),
    /// over this many blocks.
    measured_ready: Option<u32>,
    /// Frames processed, so one in [`TIME_EVERY`] is timed.
    count: u64,
    /// The SDK passes' times as last measured, ms: restore, upscale, RTX HDR.
    pass_ms: [f32; 3],
    frame_gen: Option<FrameGenPass>,
    /// Frame generation couldn't be started like this, and why.
    frame_gen_failed: Option<(FrameGenKey, String)>,
    /// NVIDIA's couldn't be started like this (its card's too old, say), and why: ours
    /// runs instead, without NVIDIA's being tried again each frame.
    nvidia_failed: Option<(FrameGenKey, String)>,
}

/// Streams engines are done with, for the next. The SDK's effects are kept loaded to be
/// used again (loading leaks GPU memory: see `Effect::used`), but only work on the stream
/// they were loaded on, so videos played one after another get the same one.
static STREAMS: std::sync::Mutex<Vec<Arc<Stream>>> = std::sync::Mutex::new(Vec::new());

impl Drop for GpuState {
    fn drop(&mut self) {
        // Its effects are finished with first (their drops wait for the stream).
        self.chain = None;
        self.true_hdr = None;
        self.frame_gen = None;
        if self.stream.sync().is_ok() {
            STREAMS.lock().unwrap_or_else(|p| p.into_inner()).push(self.stream.clone());
        }
    }
}

/// The SDK's passes are timed (by waiting for the GPU either side) one frame in this many;
/// the rest run without waits, and show the last times measured.
const TIME_EVERY: u64 = 10;

impl GpuState {
    fn new() -> Result<Self> {
        let cuda = Cuda::get()?;
        let conv = Converter::new(cuda)?;
        let stream = match STREAMS.lock().unwrap_or_else(|p| p.into_inner()).pop() {
            Some(s) => s,
            None => Arc::new(Stream::new(cuda)?),
        };
        let events = [(); 11].map(|_| Event::new(cuda));
        let events = match events {
            [Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f), Ok(g), Ok(h), Ok(i), Ok(j), Ok(k)] => {
                [a, b, c, d, e, f, g, h, i, j, k]
            }
            _ => anyhow::bail!("couldn't create GPU timing events"),
        };
        let sdk = Sdk::get().map_err(|e| format!("{e:#}"));
        Ok(Self {
            measured_ready: None,
            shrink: None,
            shrink_failed: false,
            skin: None,
            skin_failed: false,
            denoise: None,
            denoise_last: None,
            denoise_failed: false,
            deblur: None,
            deblur_last: None,
            deblur_failed: false,
            ours: None,
            ours_failed: false,
            supersample_ms: 0.0,
            supersample_frames: 0,
            supersample_backoff: None,
            count: 0,
            pass_ms: [0.0; 3],
            frame_gen: None,
            frame_gen_failed: None,
            nvidia_failed: None,
            cuda,
            sdk,
            stream,
            events,
            conv,
            chain: None,
            chain_error: None,
            true_hdr: None,
            true_hdr_error: None,
            own_hdr: None,
            own_hdr_frames: 0,
            steady: None,
            cuts: CutFinder {
                small: DeviceBuffer::new(cuda, (CUT_W * CUT_H * 4) as usize)?,
                host: PinnedBuffer::new(cuda, (CUT_W * CUT_H * 4) as usize)?,
                last: None,
                cuts: 0,
            },
            measured: DeviceBuffer::new(cuda, 8)?,
            measured_host: PinnedBuffer::new(cuda, 8)?,
        })
    }
}

/// How much a picture's shrunk first, when it's shown well below its size: the smallest of
/// these that's still no smaller than it's shown, so the display shrinks the rest (by less
/// than 1.5) and the size doesn't change with every step of a window being resized.
const SHRINK_STEPS: [(u32, u32); 4] = [(1, 4), (3, 8), (1, 2), (3, 4)];

/// The size to shrink a `source` picture shown at `target` to before working on it, if
/// it's shown well below its size; not when Sharpsight's upscaler's asked to supersample
/// (it wants the picture as it is), nor with SHARPSIGHT_NO_SHRINK set (to compare).
///
/// Nor by the last step (3/4) for video up to 1080p (either way up) that VSR cleans up at
/// its own size: shrunk first, its 8-pixel compression blocks land between pixels and VSR
/// clears less of them, which sharpening then shows (docs/research.md); at that size VSR
/// on the whole picture costs little more.
pub fn shrink_size(e: &Enhance, source: (u32, u32), target: (u32, u32)) -> Option<(u32, u32)> {
    if supersamples(e, source) || target.0 == 0 || target.1 == 0 || std::env::var_os("SHARPSIGHT_NO_SHRINK").is_some() {
        return None;
    }
    let cleaned = cfg!(not(target_os = "macos"))
        && e.enabled
        && e.upscale.mode() != Mode::Bicubic
        && source.0.min(source.1) <= 1080
        && source.0.max(source.1) <= 1920;
    SHRINK_STEPS.iter().filter(|&&step| !(cleaned && step == (3, 4))).find_map(|&(n, d)| {
        let size = (source.0 * n / d / 2 * 2, source.1 * n / d / 2 * 2);
        (size.0 >= target.0 && size.1 >= target.1 && size.0 >= 64 && size.1 >= 64).then_some(size)
    })
}

/// Whether Sharpsight's upscaler supersamples a `source` picture this size: makes it twice
/// the size even when it's shown no bigger, as the setting says (Auto: up to 1080p).
pub fn supersamples(e: &Enhance, source: (u32, u32)) -> bool {
    e.enabled
        && e.upscale.family == Family::Sharpsight
        && e.upscale.ours_supersample.applies(source)
        && source.0 * 2 <= 8192
        && source.1 * 2 <= 8192
}

/// The size VSR makes frames, if it upscales at all: the shown size (or a multiple of the
/// video's), when that's bigger than the video (VSR can't shrink).
pub fn upscale_size(e: &Enhance, source: (u32, u32), target: (u32, u32)) -> Option<(u32, u32)> {
    let (w, h) = match e.output {
        OutputSize::Fit => target,
        OutputSize::Scale(s) => ((source.0 as f32 * s).round() as u32, (source.1 as f32 * s).round() as u32),
        OutputSize::Supersample => supersample(source, target).unwrap_or(target),
    };
    // Even sizes, as the SDK prefers; at most 4K-ish times two, to bound memory.
    let (w, h) = ((w / 2 * 2).min(8192), (h / 2 * 2).min(8192));
    if w > source.0 && h > source.1 {
        Some((w, h))
    } else if e.upscale.mode() != Mode::Bicubic && source.0 <= 8192 && source.1 <= 8192 {
        // Shown no bigger than the video (4K on a 4K screen, say): VSR still cleans it up,
        // at the video's own size, as it won't make pictures smaller; the display scales.
        Some(source)
    } else {
        None
    }
}

/// The most pixels supersampling makes (4K's): past it, VSR's time grows for little gain.
const SUPERSAMPLE_MOST: u64 = 3840 * 2160;

/// The size to supersample to: the next whole multiple of `source` above `target`, if it's
/// shown at an in-between size, and that's no more than 4K.
fn supersample(source: (u32, u32), target: (u32, u32)) -> Option<(u32, u32)> {
    let r = (target.0 as f64 / source.0.max(1) as f64).max(target.1 as f64 / source.1.max(1) as f64);
    if r <= 1.0 || (r - r.round()).abs() < 0.05 {
        return None;
    }
    let k = r.ceil();
    let size = ((source.0 as f64 * k) as u32, (source.1 as f64 * k) as u32);
    (size.0 as u64 * size.1 as u64 <= SUPERSAMPLE_MOST).then_some(size)
}

impl Gpu {
    /// Makes `frame` ready to show in `slot`, with any in-betweens before it (their times,
    /// and slots from `spare`).
    #[cfg_attr(target_os = "macos", allow(unreachable_code, unused_variables, unused_mut))]
    fn process(
        &mut self,
        frame: &Frame,
        mut slot: Slot,
        enhance: &Enhance,
        target: (u32, u32),
        run: &Run,
        spare: &mut Vec<Slot>,
    ) -> Result<Processed> {
        #[cfg(target_os = "macos")]
        return self.process_metal(frame, slot, enhance, target, run, spare);
        let (compare, decode_ms, path) = (run.compare, run.decode_ms, run.path.clone());
        if self.state.is_none() && self.failed.is_none() {
            match GpuState::new() {
                Ok(s) => self.state = Some(s),
                Err(e) => self.failed = Some(format!("{e:#}")),
            }
        }
        let Some(g) = &mut self.state else {
            anyhow::bail!("the GPU can't be used: {}", self.failed.as_deref().unwrap_or("?"));
        };
        g.cuda.enter()?;
        // Only the region's worked on: the planes are read from its corner, at its size.
        let mut l = frame.layout;
        let region = self.region.map(|r| region_pixels(&l, r));
        let full = (l.width, l.height);
        if let Some((_, _, rw, rh)) = region {
            (l.width, l.height) = (rw, rh);
        }
        // Supersampling on Auto, given up at this size if the GPU didn't keep up.
        if g.supersample_backoff.is_some_and(|t| t != target) {
            g.supersample_backoff = None;
            g.supersample_ms = 0.0;
            g.supersample_frames = 0;
        }
        let backed_off;
        let enhance = if g.supersample_backoff.is_some() && enhance.upscale.ours_supersample == Supersample::Auto {
            let mut e = enhance.clone();
            e.upscale.ours_supersample = Supersample::Off;
            backed_off = e;
            &backed_off
        } else {
            enhance
        };
        // Shown well below its size (a 4K video in a window), it's shrunk first, so all that
        // follows works on the pixels shown.
        let shrink = if g.shrink_failed { None } else { shrink_size(enhance, (l.width, l.height), target) };
        if shrink.is_none() {
            g.shrink = None;
        }
        // The size before that, as frames report it (black bars are measured on it).
        let source_size = (l.width, l.height);
        let (w, h) = shrink.unwrap_or(source_size);
        let stream = g.stream.clone();
        let ev = &g.events;
        ev[0].record(&stream)?;

        // Deep sources, and colours that are worked on, go to VSR in 10 bits (all it takes
        // beside 8), or without it to the display in half floats.
        let mut key = ChainKey {
            source: (w, h),
            restore: enhance.restore.mode().is_some(),
            upscale: upscale_size(enhance, (w, h), target),
        };
        // Sharpsight's own upscaler in VSR's upscaling's place: shown bigger than the
        // video (or at any size, supersampling), to exactly twice its size (the display
        // scales the rest). VSR's chain still
        // restores first, if that's on. HDR goes to it as VSR's does: PQ in 10 bits for an
        // HDR display (trained on SDR, it still beats bicubic there: docs/research.md), or
        // made SDR first for an SDR one.
        let upscaled_bigger = key.upscale.is_some_and(|(uw, uh)| uw > w && uh > h);
        let ours = enhance.enabled
            && enhance.upscale.family == Family::Sharpsight
            && !g.ours_failed
            && match key.upscale {
                Some((uw, uh)) if uw > w && uh > h => true,
                // Shown no bigger than the video: if it supersamples.
                _ => supersamples(enhance, (w, h)),
            };
        // Or blended into VSR's upscale: both exactly twice the size.
        let blend = enhance.enabled
            && enhance.upscale.blend > 0.0
            && !matches!(enhance.upscale.family, Family::Bicubic | Family::Sharpsight)
            && !g.ours_failed
            && w * 2 <= 8192
            && h * 2 <= 8192
            && key.upscale.is_some_and(|(uw, uh)| uw > w && uh > h);
        if ours {
            key.upscale = None;
        } else if blend {
            key.upscale = Some((w * 2, h * 2));
        } else {
            g.ours = None;
        }
        let vsr = enhance.enabled && g.sdk.is_ok() && (key.restore || key.upscale.is_some());

        // Auto: its choice of level and frame generation, in place of the ones set.
        let auto = enhance.auto && enhance.enabled;
        // Frame generation wanted, with room on the display for it.
        let most = most_between(w, h);
        let wants_frame_gen = enhance.enabled
            && enhance.frame_gen.rate(1.0 / run.frame_time, self.screen.refresh_hz, self.screen.speed, most).is_some();
        let now = self.epoch.get_or_insert_with(Instant::now).elapsed().as_secs_f64();
        let chosen;
        let enhance = if auto {
            let s = crate::auto::Situation {
                family: enhance.upscale.family,
                multiplier: enhance.frame_gen.multiplier(
                    1.0 / run.frame_time,
                    self.screen.refresh_hz,
                    self.screen.speed,
                    most,
                ),
                output: key.upscale.filter(|_| vsr),
            };
            let budget = (run.frame_time / self.screen.speed.max(0.1)) as f32 * 1000.0;
            let c = self.auto.choose(s, budget, now);
            let mut e = enhance.clone();
            e.upscale.level = c.level;
            match c.frame_gen {
                Some(q) => e.frame_gen.quality = q,
                None => e.frame_gen.enabled = false,
            }
            chosen = e;
            &chosen
        } else {
            enhance
        };

        // Upload, for pictures decoded on the CPU.
        let (mut ptrs, mut pitches, uploaded) = match &frame.src {
            Src::Picture(pic) => g.conv.upload(pic, &stream)?,
            Src::Gpu(buf) => (buf.ptrs(), buf.pitches(), false),
        };
        if let Some((x, y, _, _)) = region {
            offset_planes(&l, &mut ptrs, &pitches, x, y);
        }
        ev[1].record(&stream)?;
        if let Some((sw, sh)) = shrink {
            let yuv = Converter::picture(&l, &ptrs, &pitches);
            if g.shrink.as_ref().is_none_or(|b| !b.fits(sw, sh, &yuv)) {
                g.shrink = None;
                g.shrink = Some(ShrinkBuffers::new(g.cuda, sw, sh, &yuv)?);
            }
            let bufs = g.shrink.as_ref().expect("just made");
            // SAFETY: the planes are the frame's, kept until the stream's past the frame;
            // the buffers are ours, kept while shrinking goes on.
            let shrunk = Shrinker::get(g.cuda).and_then(|s| unsafe { s.apply(&stream, &yuv, sw, sh, bufs) });
            match shrunk {
                Ok((p, pi)) => {
                    let n = ptrs.len();
                    (ptrs, pitches) = (p[..n].to_vec(), pi[..n].to_vec());
                    (l.width, l.height) = (sw, sh);
                }
                Err(e) => {
                    // Not again; this frame can't be shown at the size it was set up for.
                    g.shrink_failed = true;
                    return Err(e.context("shrinking the picture"));
                }
            }
        }
        ev[10].record(&stream)?;

        // How this frame follows the one a pass last ran on: the same again, the next (a
        // frame later, or up to half one more, for timestamps' rounding), or anything else,
        // which starts again.
        let step_from = |last: Option<f64>| match last {
            Some(t) if (t - frame.pts).abs() < 1e-6 => Step::Same,
            Some(t) if frame.pts > t && frame.pts - t < 1.5 * run.frame_time => Step::Next,
            _ => Step::Restart,
        };

        // Denoising, first of all (it was trained on the luma as it comes, noise and
        // compression together), into a plane of its own, from this frame and the two
        // before. Not on PQ or RGB, as the deblur.
        let mut ran_denoise = false;
        if enhance.enabled
            && enhance.denoise > 0.0
            && l.colours.transfer != Transfer::Pq
            && l.matrix != YuvMatrix::Gbr
            && !g.denoise_failed
        {
            let step = step_from(g.denoise_last);
            let yuv = Converter::picture(&l, &ptrs, &pitches);
            match luma_net(g.cuda, LumaNet::Denoise, &mut g.denoise, &stream, &yuv, enhance.denoise, step) {
                Ok((p, pitch)) => {
                    (ptrs[0], pitches[0]) = (p, pitch);
                    ran_denoise = true;
                }
                Err(e) => {
                    log::warn!("denoising: {e:#}");
                    g.denoise_failed = true;
                }
            }
        }
        g.denoise_last = ran_denoise.then_some(frame.pts);
        ev[9].record(&stream)?;

        // Motion deblur (it was trained on the luma as it comes), into a plane of its own,
        // from this frame and the two before.
        let mut ran_deblur = false;
        if enhance.enabled
            && enhance.motion_deblur > 0.0
            && l.colours.transfer != Transfer::Pq
            && l.matrix != YuvMatrix::Gbr
            && !g.deblur_failed
        {
            let step = step_from(g.deblur_last);
            let yuv = Converter::picture(&l, &ptrs, &pitches);
            match luma_net(g.cuda, LumaNet::Deblur, &mut g.deblur, &stream, &yuv, enhance.motion_deblur, step) {
                Ok((p, pitch)) => {
                    (ptrs[0], pitches[0]) = (p, pitch);
                    ran_deblur = true;
                }
                Err(e) => {
                    log::warn!("motion deblur: {e:#}");
                    g.deblur_failed = true;
                }
            }
        }
        g.deblur_last = ran_deblur.then_some(frame.pts);
        ev[8].record(&stream)?;

        // Skin texture, on the luma, before anything else reads it. It's written to a plane
        // of its own: the frame's kept as decoded (it can be shown again). Not on PQ, whose
        // brightness steps are nothing like the SDR video it was trained on, or RGB.
        let mut ran_skin = false;
        if enhance.enabled
            && enhance.skin > 0.0
            && l.colours.transfer != Transfer::Pq
            && l.matrix != YuvMatrix::Gbr
            && !g.skin_failed
        {
            let yuv = Converter::picture(&l, &ptrs, &pitches);
            match skin_texture(g.cuda, &mut g.skin, &stream, &yuv, enhance.skin) {
                Ok((p, pitch)) => {
                    (ptrs[0], pitches[0]) = (p, pitch);
                    ran_skin = true;
                }
                Err(e) => {
                    log::warn!("skin texture: {e:#}");
                    g.skin_failed = true;
                }
            }
        }
        ev[7].record(&stream)?;

        // HDR: how bright this scene is, to tone map for it.
        let mut colours = l.colours;
        let mut measured_peak = None;
        if colours.transfer == Transfer::Pq && self.screen.measure {
            // The last frame's measurement (one frame late doesn't show, and the meter
            // smooths over many), so nothing waits for this one's.
            if let Some(blocks) = g.measured_ready {
                let b = g.measured_host.bytes();
                let max = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                let sum = f32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                let peak = self.meter.update(max, sum / blocks.max(1) as f32);
                let nits = sharpsight_cuda::kernels::pq_nits(peak).clamp(10.0, 10000.0);
                colours.peak = nits;
                measured_peak = Some(nits);
            }
            let yuv = Converter::picture(&l, &ptrs, &pitches);
            // SAFETY: the planes stay valid till the stream's synced, at the end.
            unsafe { g.conv.kernels.measure_pq(&stream, &yuv, &g.measured)? };
            let copy = Copy2d { src: g.measured.mem(8), dst: g.measured_host.mem(8), row_bytes: 8, rows: 1 };
            // SAFETY: our buffers, 8 bytes each; read next frame, after this one's synced.
            unsafe { copy.enqueue(&stream)? };
            let (bw, bh) = sharpsight_cuda::kernels::measure_blocks(w, h);
            g.measured_ready = Some(bw * bh);
        } else {
            g.measured_ready = None;
        }
        let (mut colour_target, encoding) = self.screen.target(&colours, vsr || ours);
        // Colour brought to full size is part of showing the video at all; debanding
        // changes it, so it's an enhancement.
        colour_target.chroma_from_luma = if enhance.chroma_from_luma { 1.0 } else { 0.0 };
        if enhance.enabled {
            colour_target.deband = enhance.deband;
        }
        let stage = ColourStage::plan(&colours, &colour_target);
        // RTX HDR or ours: SDR video, made HDR for an HDR display. They take 8-bit only.
        let sdr_to_hdr = enhance.enabled
            && enhance.hdr.enabled
            && (enhance.hdr.ours || g.sdk.is_ok())
            && !colours.transfer.is_hdr()
            && self.screen.hdr.is_some();
        // Debanded gradients have steps finer than 8 bits: they're kept, or dithered.
        let deep = l.bits > 8 || stage.is_some() || colour_target.deband > 0.0;
        let pixel = match (deep && !sdr_to_hdr, vsr || ours) {
            (false, _) => Pixel::Rgba8,
            (true, true) => Pixel::Rgb10a2,
            (true, false) => Pixel::RgbaF16,
        };

        // Convert to RGBA.
        if g.conv.convert(&l, &ptrs, &pitches, &stream, &colour_target, pixel, colours)? {
            g.chain = None;
        }
        let rgba = g.conv.rgba.as_ref().expect("converted");
        ev[2].record(&stream)?;
        // Steadying: a small picture of it, to find the camera's motion in (after the sync).
        let steadying = enhance.enabled && enhance.steady > 0.0 && w >= 64 && h >= 64;
        if steadying {
            let size = (crate::steady::SMALL_W, ((crate::steady::SMALL_W * h) as f32 / w as f32).round() as u32);
            if g.steady.as_ref().is_none_or(|p| p.size != size) {
                let bytes = (size.0 * size.1 * 4) as usize;
                g.steady = Some(SteadyPass {
                    size,
                    small: DeviceBuffer::new(g.cuda, bytes)?,
                    host: PinnedBuffer::new(g.cuda, bytes)?,
                    steady: Default::default(),
                    last: None,
                });
            }
            let p = g.steady.as_mut().expect("just made");
            let yuv = YuvPicture { colours, ..Converter::picture(&l, &ptrs, &pitches) };
            let row = (p.size.0 * 4) as usize;
            // SAFETY: as the cuts' picture: the planes stay valid till the stream's synced;
            // the buffers are ours, of this size, and read after that.
            unsafe {
                g.conv.kernels.thumbnail(&stream, &yuv, &Target::SDR, p.small.ptr(), row, p.size.0, p.size.1)?;
                Copy2d { src: p.small.mem(row), dst: p.host.mem(row), row_bytes: row, rows: p.size.1 as usize }
                    .enqueue(&stream)?;
            }
        } else {
            g.steady = None;
        }
        // With frame generation, a small picture of it, to find cuts in.
        let find_cuts = enhance.enabled && enhance.frame_gen.enabled;
        if find_cuts {
            let yuv = YuvPicture { colours, ..Converter::picture(&l, &ptrs, &pitches) };
            // SAFETY: the planes stay valid till the stream's synced; the buffers are ours,
            // CUT_W x CUT_H x 4 bytes, and read after that.
            unsafe {
                g.conv.kernels.thumbnail(
                    &stream,
                    &yuv,
                    &Target::SDR,
                    g.cuts.small.ptr(),
                    (CUT_W * 4) as usize,
                    CUT_W,
                    CUT_H,
                )?;
                let row = (CUT_W * 4) as usize;
                Copy2d { src: g.cuts.small.mem(row), dst: g.cuts.host.mem(row), row_bytes: row, rows: CUT_H as usize }
                    .enqueue(&stream)?;
            }
        }

        // The enhancement chain, rebuilt when sizes or the kind of pass change.
        let mut chain_desc = String::from("off");
        let mut rebuilt = false;
        let mut ran_restore = false;
        let mut ran_upscale = false;
        // The SDK does some of its work on streams of its own, which events on ours don't
        // see (it shows up in whatever's next), so each pass is timed from an idle stream to
        // its end: one frame in TIME_EVERY (and the first after a change), as the waits
        // keep the GPU from running ahead; the others show the last times.
        let (mut restore_cpu, mut upscale_cpu) = (0.0f32, 0.0f32);
        let timed = g.count.is_multiple_of(TIME_EVERY) || g.chain.as_ref().is_none_or(|c| c.key != key);
        g.count += 1;
        if enhance.enabled {
            match &g.sdk {
                Err(e) => {
                    chain_desc = "unavailable".into();
                    g.chain_error = Some(e.clone());
                }
                Ok(sdk) if vsr => {
                    let sdk = *sdk;
                    if g.chain.as_ref().is_none_or(|c| c.key != key) {
                        g.chain = None;
                        rebuilt = true;
                        let t = Instant::now();
                        let built = build_chain(sdk, &stream, rgba, key, enhance);
                        log::debug!("built the chain for {key:?} in {:.0} ms", t.elapsed().as_secs_f64() * 1000.0);
                        match built {
                            Ok(c) => {
                                g.chain = Some(c);
                                g.chain_error = None;
                            }
                            Err(e) => {
                                log::warn!("enhancement: {e:#}");
                                g.chain_error = Some(format!("{e:#}"));
                            }
                        }
                    }
                    if let Some(c) = &mut g.chain {
                        let mut parts = Vec::new();
                        if let (Some((sr, _)), Some(mode)) = (&mut c.restore, enhance.restore.mode()) {
                            sr.set_mode(mode)?;
                            sr.set_strength(enhance.restore.strength)?;
                            if timed {
                                stream.sync()?;
                            }
                            let t = Instant::now();
                            sr.run()?;
                            if timed {
                                stream.sync()?;
                                g.pass_ms[0] = t.elapsed().as_secs_f32() * 1000.0;
                            }
                            restore_cpu = g.pass_ms[0];
                            ran_restore = true;
                            parts.push(mode_label(mode));
                        }
                        ev[3].record(&stream)?;
                        if let Some((sr, _)) = &mut c.upscale {
                            let mode = enhance.upscale.mode();
                            sr.set_mode(mode)?;
                            sr.set_strength(enhance.upscale.strength)?;
                            if timed {
                                stream.sync()?;
                            }
                            let t = Instant::now();
                            sr.run()?;
                            let recover = enhance.upscale.recover.clamp(0.0, 1.0);
                            let recovered = match (&c.residual, &c.upscale) {
                                (Some((res, pitch)), Some((_, out))) if recover > 0.0 => {
                                    // SAFETY: the chain's planes and scratch, the sizes given,
                                    // kept until it's rebuilt (after the stream's done).
                                    unsafe {
                                        g.conv.kernels.recover_detail(
                                            &stream,
                                            &rgba.packed(),
                                            &out.packed(),
                                            res.ptr(),
                                            *pitch,
                                            recover,
                                        )?
                                    };
                                    true
                                }
                                _ => false,
                            };
                            if timed {
                                stream.sync()?;
                                g.pass_ms[1] = t.elapsed().as_secs_f32() * 1000.0;
                            }
                            upscale_cpu = g.pass_ms[1];
                            ran_upscale = true;
                            parts.push(if c.key.upscale == Some(c.key.source) {
                                format!("{} at the video's own size", mode_label(mode))
                            } else {
                                mode_label(mode)
                            });
                            if recovered {
                                parts.push(format!("detail recovered ({:.0}%)", recover * 100.0));
                            }
                        }
                        chain_desc = parts.join(", then ");
                    }
                }
                Ok(_) => {
                    // Nothing to do: bicubic, no restoring, and shown no bigger than the video.
                    g.chain = None;
                    g.chain_error = None;
                    chain_desc = "none (bicubic, and shown no bigger than the video)".into();
                }
            }
        }
        if !ran_restore {
            ev[3].record(&stream)?;
        }
        let mut ran_ours = false;
        // VSR's upscale, to blend ours into.
        let vsr_out = match &g.chain {
            Some(Chain { upscale: Some((_, p)), .. }) if blend && ran_upscale => Some(p.packed()),
            _ => None,
        };
        if ours || vsr_out.is_some() {
            let src = match &g.chain {
                Some(Chain { restore: Some((_, p)), .. }) if ran_restore => p,
                _ => rgba,
            };
            // Blending, VSR's time's in the pass's (from before VSR ran).
            if timed && vsr_out.is_none() {
                stream.sync()?;
            }
            let t = Instant::now();
            let (strength, ultra) = if ours {
                (enhance.upscale.strength.clamp(0.0, 1.0), Family::Sharpsight.step(enhance.upscale.level) == 1)
            } else {
                (1.0, false)
            };
            let net = if ultra { Net::Full } else { Net::Half };
            let mix = vsr_out.as_ref().map(|v| (v, crate::settings::BLEND));
            match our_upscale(g.cuda, &mut g.ours, &stream, net, src, mix, strength, frame.pts, run.frame_time) {
                Ok(()) => {
                    if timed {
                        stream.sync()?;
                        if mix.is_some() {
                            g.pass_ms[1] += t.elapsed().as_secs_f32() * 1000.0;
                        } else {
                            g.pass_ms[1] = t.elapsed().as_secs_f32() * 1000.0;
                        }
                    }
                    upscale_cpu = g.pass_ms[1];
                    ran_upscale = true;
                    ran_ours = true;
                    let what = match mix {
                        Some(_) => "blended with Sharpsight's upscaler".to_string(),
                        None => format!(
                            "Sharpsight's upscaler ({}) to twice the size ({:.0}%)",
                            if ultra { "Ultra" } else { "Normal" },
                            strength * 100.0
                        ),
                    };
                    chain_desc = if ran_restore || mix.is_some() { format!("{chain_desc}, then {what}") } else { what };
                }
                Err(e) => {
                    log::warn!("Sharpsight's upscaler: {e:#}");
                    g.ours_failed = true;
                    g.ours = None;
                }
            }
        }
        ev[4].record(&stream)?;

        // What's shown: the chain's last output, or the converted picture, then RTX HDR's.
        let mut last: &Plane = match &g.chain {
            _ if ran_ours => &g.ours.as_ref().expect("ran").out,
            Some(Chain { upscale: Some((_, p)), .. }) if ran_upscale => p,
            Some(Chain { restore: Some((_, p)), .. }) if ran_restore => p,
            _ => rgba,
        };
        let mut hdr_cpu = None;
        let mut shown_encoding = encoding;
        if sdr_to_hdr && enhance.hdr.ours {
            g.true_hdr = None;
            let built = (|| -> Result<()> {
                anyhow::ensure!(last.pixel == Pixel::Rgba8, "it takes 8-bit pictures");
                if g.own_hdr.as_ref().is_none_or(|p| (p.width, p.height) != (last.width, last.height)) {
                    g.own_hdr = Some(Plane::with_pixel(g.cuda, last.width, last.height, Pixel::Rgb10a2)?);
                }
                let out = g.own_hdr.as_ref().expect("made");
                let h = &enhance.hdr;
                let look = HdrLook::from_settings(
                    self.screen.sdr_white,
                    h.middle_gray,
                    h.contrast,
                    h.saturation,
                    h.peak_nits,
                    h.debanding,
                );
                g.own_hdr_frames = g.own_hdr_frames.wrapping_add(1);
                // SAFETY: both planes are ours and outlive the stream's work on them.
                unsafe {
                    SdrToHdr::get(g.cuda)?.apply(
                        &stream,
                        (last.buf.ptr(), last.pitch),
                        (out.buf.ptr(), out.pitch),
                        last.width,
                        last.height,
                        look,
                        g.own_hdr_frames,
                    )
                }
            })();
            match built {
                Ok(()) => {
                    g.true_hdr_error = None;
                    // Timed by the events either side (0: none on the CPU).
                    hdr_cpu = Some(0.0);
                    last = g.own_hdr.as_ref().expect("made");
                    shown_encoding = Encoding::Pq;
                }
                Err(e) => {
                    log::warn!("Sharpsight's SDR to HDR: {e:#}");
                    g.true_hdr_error = Some(format!("{e:#}"));
                }
            }
        } else if sdr_to_hdr && let Ok(sdk) = &g.sdk {
            g.own_hdr = None;
            let key = (last.buf.ptr(), last.width, last.height);
            if g.true_hdr.as_ref().is_none_or(|t| t.key != key) {
                g.true_hdr = None;
                rebuilt = true;
                let built = (|| -> Result<TrueHdrPass> {
                    let out = Plane::with_pixel(g.cuda, last.width, last.height, Pixel::Rgb10a2)?;
                    let effect =
                        TrueHdr::new(sdk, last.view(sdk)?, out.view(sdk)?, enhance.hdr.tuning(), stream.clone())?;
                    Ok(TrueHdrPass { key, effect, out })
                })();
                match built {
                    Ok(t) => {
                        g.true_hdr = Some(t);
                        g.true_hdr_error = None;
                    }
                    Err(e) => {
                        log::warn!("RTX HDR: {e:#}");
                        g.true_hdr_error = Some(format!("{e:#}"));
                    }
                }
            }
            if let Some(t) = &mut g.true_hdr {
                t.effect.set_tuning(enhance.hdr.tuning())?;
                if timed {
                    stream.sync()?;
                }
                let started = Instant::now();
                t.effect.run()?;
                if timed {
                    stream.sync()?;
                    g.pass_ms[2] = started.elapsed().as_secs_f32() * 1000.0;
                }
                hdr_cpu = Some(g.pass_ms[2]);
                last = &t.out;
                shown_encoding = Encoding::Pq;
            }
        } else {
            g.true_hdr = None;
            g.own_hdr = None;
            if !sdr_to_hdr {
                g.true_hdr_error = None;
            }
        }
        ev[6].record(&stream)?;
        let shown_is_source = std::ptr::eq(last, rgba);
        let mut enhanced = read_back(g.cuda, &stream, last, slot.enhanced.take(), &mut self.share)?;
        enhanced.encoding = shown_encoding;
        slot.enhanced = Some(enhanced);
        slot.source = if compare && !shown_is_source {
            let mut s = read_back(g.cuda, &stream, rgba, slot.source.take(), &mut self.share)?;
            s.encoding = encoding;
            Some(s)
        } else {
            None
        };
        ev[5].record(&stream)?;
        stream.sync()?;
        // Its luma, roughly (green's most of it).
        let small = find_cuts.then(|| g.cuts.host.bytes().as_chunks::<4>().0.iter().map(|p| p[1]).collect::<Vec<u8>>());
        // The crop window's place: the same as last time for the same frame again, from the
        // motion since the last for the next one, and from the middle otherwise.
        let steady_started = Instant::now();
        let steady = g.steady.as_mut().map(|p| {
            let margin = crate::steady::margin(enhance.steady);
            let offset = match p.last {
                Some((t, o)) if (t - frame.pts).abs() < 1e-6 => o,
                last => {
                    if !last.is_some_and(|(t, _)| frame.pts > t && frame.pts - t < 1.5 * run.frame_time) {
                        p.steady.reset();
                    }
                    let luma: Vec<u8> = p.host.bytes().as_chunks::<4>().0.iter().map(|c| c[1]).collect();
                    let small =
                        crate::steady::Small { width: p.size.0 as usize, height: p.size.1 as usize, luma: &luma };
                    p.steady.next(&small, run.frame_time, margin)
                }
            };
            p.last = Some((frame.pts, offset));
            [offset.0, offset.1, margin]
        });
        let steady_ms = steady.map(|_| steady_started.elapsed().as_secs_f32() * 1000.0);

        // Frame generation, after everything else: in-betweens of the last frame and this.
        let fps = 1.0 / run.frame_time;
        let rate = if enhance.enabled {
            enhance.frame_gen.rate(fps, self.screen.refresh_hz, self.screen.speed, most)
        } else {
            None
        };
        let cut = g.cuts.cut(&small);
        let mut hidden = false;
        let mut shown_rate = None;
        let mut between = Vec::new();
        let mut framegen_ms = None;
        let framegen = if auto && !enhance.frame_gen.enabled && wants_frame_gen {
            g.frame_gen = None;
            Some("off: Auto found no room for it".into())
        } else if !enhance.enabled || !enhance.frame_gen.enabled {
            g.frame_gen = None;
            None
        } else if rate.is_none() {
            g.frame_gen = None;
            let speed = self.screen.speed;
            Some(format!(
                "off: the video's {:.0} fps as played, and the display shows {:.0}: nothing to add",
                fps * speed,
                self.screen.refresh_hz * speed
            ))
        } else if let Some(rate) = rate {
            let sdk = g.sdk.as_ref().ok().copied();
            // NVIDIA's unless Sharpsight's is chosen; Sharpsight's too where NVIDIA's can't
            // run (no SDK, 16-bit float frames, a card it doesn't start on), saying why.
            let nvidia = (last.width, last.height, last.pixel, enhance.frame_gen.quality, false);
            let instead = if enhance.frame_gen.ours {
                None
            } else if last.pixel == Pixel::RgbaF16 {
                Some("NVIDIA's takes 8- or 10-bit frames, and these are 16-bit float".to_string())
            } else if sdk.is_none() {
                Some("NVIDIA's needs its SDK (run setup)".to_string())
            } else if let Some((_, e)) = g.nvidia_failed.as_ref().filter(|(k, _)| *k == nvidia) {
                Some(format!("NVIDIA's couldn't start: {e}"))
            } else {
                if g.frame_gen.as_ref().is_none_or(|f| f.key != nvidia) {
                    g.frame_gen = None;
                    match build_frame_gen(g.cuda, sdk, &stream, nvidia) {
                        Ok(f) => {
                            g.frame_gen = Some(f);
                            g.nvidia_failed = None;
                        }
                        Err(e) => {
                            log::warn!("NVIDIA's frame generation, so Sharpsight's instead: {e:#}");
                            g.nvidia_failed = Some((nvidia, format!("{e:#}")));
                        }
                    }
                }
                g.nvidia_failed.as_ref().map(|(_, e)| format!("NVIDIA's couldn't start: {e}"))
            };
            let ours = enhance.frame_gen.ours || instead.is_some();
            let key = (last.width, last.height, last.pixel, enhance.frame_gen.quality, ours);
            if g.frame_gen.as_ref().is_none_or(|f| f.key != key)
                && g.frame_gen_failed.as_ref().is_none_or(|(k, _)| *k != key)
            {
                g.frame_gen = None;
                match build_frame_gen(g.cuda, sdk, &stream, key) {
                    Ok(f) => {
                        g.frame_gen = Some(f);
                        g.frame_gen_failed = None;
                    }
                    Err(e) => {
                        log::warn!("frame generation: {e:#}");
                        g.frame_gen_failed = Some((key, format!("{e:#}")));
                    }
                }
            }
            match &mut g.frame_gen {
                Some(f) => {
                    let started = Instant::now();
                    f.previous.copy_from(&f.current, &stream)?;
                    f.current.copy_from(last, &stream)?;
                    let before = f.at.replace(frame.pts);
                    let gap = before.map(|b| frame.pts - b);
                    if let FrameMaker::Ours(m) = &mut f.maker {
                        // SAFETY: our plane, kept until the next frame's copied in (later on
                        // this stream).
                        unsafe { m.push(&stream, f.current.frame_ref(), before.is_some() && !cut)? };
                    }
                    // Only between frames that follow each other (a seek forgets the last),
                    // and as many as fit this gap: with a variable frame rate, gaps differ.
                    if cut {
                        g.cuts.cuts += 1;
                    }
                    if let Some(gap) = gap
                        && !run.after_skip
                        && !f.variable
                        && gap > 0.0
                        && gap < 0.5
                        && (gap / run.frame_time - 1.0).abs() > 0.1
                    {
                        log::debug!(
                            "frame generation: a gap of {:.1} ms, the average's {:.1}: a variable frame rate",
                            gap * 1000.0,
                            run.frame_time * 1000.0
                        );
                        f.variable = true;
                    }
                    // A long gap's still a gap, with a variable frame rate (a phone's in the
                    // dark, a screen recording's while nothing moves); otherwise it's frames
                    // passed over.
                    let longest = if f.variable { 0.5 } else { (run.frame_time * 2.5).max(0.1) };
                    // Nor after frames were passed over for being late: making more would
                    // only put it further behind.
                    if run.playing
                        && !compare
                        && !cut
                        && !run.after_skip
                        && let (Some(b), Some(gap)) = (before, gap)
                        && gap > 0.0
                        && gap < longest
                    {
                        let (times, shown) = between_times(b, gap, rate, fps, !f.variable, most);
                        hidden = !shown && !times.is_empty();
                        for t in times {
                            match &mut f.maker {
                                FrameMaker::Nvidia(e) => e.run_at(t as f32)?,
                                // SAFETY: our planes, used in this stream's order.
                                FrameMaker::Ours(m) => unsafe {
                                    m.at(
                                        &stream,
                                        f.previous.frame_ref(),
                                        f.current.frame_ref(),
                                        f.out.frame_ref(),
                                        t as f32,
                                    )?
                                },
                            }
                            let mut s = spare.pop().unwrap_or_default();
                            let mut rgba = read_back(g.cuda, &stream, &f.out, s.enhanced.take(), &mut self.share)?;
                            rgba.encoding = shown_encoding;
                            s.enhanced = Some(rgba);
                            s.source = None;
                            between.push((b + gap * t, s));
                        }
                    }
                    stream.sync()?;
                    if !between.is_empty() {
                        framegen_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
                    }
                    if run.playing && !compare {
                        shown_rate = Some(rate * self.screen.speed);
                    }
                    let note =
                        describe_frame_gen(fps, rate, self.screen.speed, enhance.frame_gen.quality, g.cuts.cuts, ours);
                    Some(match &instead {
                        Some(why) => format!("{note} ({why})"),
                        None => note,
                    })
                }
                None => {
                    Some(format!("couldn't start: {}", g.frame_gen_failed.as_ref().map_or("?", |(_, e)| e.as_str())))
                }
            }
        } else {
            // There's always a rate here: no rate is answered above.
            None
        };

        let ms = |a: usize, b: usize| ev[b].since(&ev[a]).unwrap_or(0.0);
        let stages = Stages {
            decode: decode_ms,
            deint: frame.deint_ms,
            upload: uploaded.then(|| ms(0, 1)),
            shrink: shrink.map(|_| ms(1, 10)),
            denoise: ran_denoise.then(|| ms(10, 9)),
            deblur: ran_deblur.then(|| ms(9, 8)),
            skin: ran_skin.then(|| ms(8, 7)),
            steady: steady_ms,
            convert: ms(7, 2),
            restore: ran_restore.then(|| ms(2, 3).max(restore_cpu)),
            upscale: ran_upscale.then(|| ms(3, 4).max(upscale_cpu)),
            hdr: hdr_cpu.map(|c| ms(4, 6).max(c)),
            readback: ms(6, 5),
            framegen: framegen_ms,
        };
        // Supersampling on Auto: given up (at this size) if it keeps the GPU over 80% of a
        // frame's time, so frames aren't dropped for it.
        let auto_supersampled = ran_ours && enhance.upscale.ours_supersample == Supersample::Auto && !upscaled_bigger;
        if auto_supersampled && run.playing && !compare && !rebuilt {
            let budget = (run.frame_time / self.screen.speed.max(0.1)) as f32 * 1000.0;
            let total = stages.gpu_total();
            // The first second's left out: networks and frame generation warming up.
            g.supersample_frames += 1;
            if g.supersample_frames == 60 {
                g.supersample_ms = total;
            } else if g.supersample_frames > 60 {
                g.supersample_ms += (total - g.supersample_ms) * 0.05;
            }
            if g.supersample_frames > 90 && g.supersample_ms > 0.8 * budget {
                log::info!(
                    "supersampling given up at {}x{}: {:.1} GPU ms a frame of {:.1}",
                    target.0,
                    target.1,
                    g.supersample_ms,
                    budget
                );
                g.supersample_backoff = Some(target);
            }
        }
        if auto && run.playing && !compare && !rebuilt {
            let budget = (run.frame_time / self.screen.speed.max(0.1)) as f32 * 1000.0;
            let sample = crate::auto::Sample {
                total: stages.gpu_total(),
                upscale: stages.upscale,
                framegen: stages.framegen,
                budget,
            };
            self.auto.observe(sample, now);
        }
        let format = format!(
            "{} {} {}",
            l.describe(),
            l.matrix.name(),
            if l.full_range { "full range" } else { "limited range" }
        );
        let ran_hdr = hdr_cpu.is_some();
        let hdr_name = if enhance.hdr.ours { "Sharpsight's SDR to HDR" } else { "RTX HDR" };
        if ran_hdr {
            chain_desc = if (g.chain.is_some() && (ran_restore || ran_upscale)) || ran_ours {
                format!("{chain_desc}, then {hdr_name}")
            } else {
                hdr_name.to_string()
            };
        }
        let precision = match last.pixel {
            Pixel::Rgb10a2 if ran_hdr => format!("8-bit, then 10-bit from {hdr_name}"),
            Pixel::RgbaF16 => "16-bit float".to_string(),
            Pixel::Rgb10a2 if l.bits > 10 || stage.is_some() => "10-bit, dithered".to_string(),
            Pixel::Rgb10a2 => "10-bit".to_string(),
            Pixel::Rgba8 => "8-bit".to_string(),
        };
        let info = FrameInfo {
            stages,
            skipped: 0,
            source_size,
            region: region.map(|(x, y, rw, rh)| {
                let (fw, fh) = (full.0 as f32, full.1 as f32);
                [x as f32 / fw, y as f32 / fh, rw as f32 / fw, rh as f32 / fh]
            }),
            output_size: (last.width, last.height),
            path,
            format,
            fields: frame.note.clone(),
            rate: frame.rate,
            colour: if ran_hdr {
                format!(
                    "{} {}, made HDR by RTX HDR (up to {} nits)",
                    colours.primaries.name(),
                    colours.transfer.name(),
                    enhance.hdr.peak_nits
                )
            } else {
                describe_colour(&colours, &colour_target, stage.as_ref())
            },
            precision,
            measured_peak,
            hdr_out: matches!(shown_encoding, Encoding::ScRgb | Encoding::Pq),
            hdr_error: g.true_hdr_error.clone(),
            hdr_source: colours.transfer.is_hdr(),
            chain: chain_desc,
            vsr_error: g.chain_error.clone(),
            rebuilt,
            enhanced: !shown_is_source,
            bars: None,
            steady,
            shown_rate,
            framegen,
            auto: auto.then(|| self.auto.summary(vsr || ours)).flatten(),
        };
        Ok((slot, info, between, hidden))
    }
}

/// What frame generation's doing: "24 to 60 fps (2.5 a frame), Medium quality".
fn describe_frame_gen(fps: f64, rate: f64, speed: f64, quality: FrameGenQuality, cuts: u64, ours: bool) -> String {
    let k = rate / fps;
    let each = if (k - k.round()).abs() < 0.05 { format!("{k:.0}x") } else { format!("{k:.1}x") };
    let rates = if (speed - 1.0).abs() < 0.01 {
        format!("{fps:.0} to {rate:.0} fps")
    } else {
        // At another speed, what's seen: so many of the video's frames a second, and so
        // many pictures shown.
        format!("{fps:.0} fps at {speed}x speed: {:.0} frames a second shown as {:.0}", fps * speed, rate * speed)
    };
    let cuts = match cuts {
        0 => String::new(),
        1 => ", 1 cut kept clean".into(),
        n => format!(", {n} cuts kept clean"),
    };
    let who = if ours { "Sharpsight's, " } else { "" };
    format!("{rates} ({each}), {who}{} quality{cuts}", quality.name())
}

impl CutFinder {
    /// Whether there's a cut between the last frame's small picture and this one (`small`,
    /// RGBA, copied back), which it keeps for the next.
    fn cut(&mut self, small: &Option<Vec<u8>>) -> bool {
        let Some(now) = small else {
            self.last = None;
            return false;
        };
        let cut = self.last.as_ref().is_some_and(|l| is_cut(l, now));
        self.last = Some(now.clone());
        cut
    }
}

fn build_frame_gen(
    cuda: &'static Cuda,
    sdk: Option<&'static Sdk>,
    stream: &Arc<Stream>,
    key: FrameGenKey,
) -> Result<FrameGenPass> {
    let (w, h, pixel, quality, ours) = key;
    let plane = || Plane::with_pixel(cuda, w, h, pixel);
    let (previous, current, out) = (plane()?, plane()?, plane()?);
    let maker = if ours {
        let (grid, effort) = own_frame_gen_flow(cuda, quality);
        FrameMaker::Ours(
            InBetween::new(cuda, stream, (w, h), grid, effort)
                .with_context(|| format!("starting Sharpsight's frame generation at {w}x{h}"))?,
        )
    } else {
        let sdk = sdk.context("NVIDIA's frame generation needs NVIDIA's SDK: run setup")?;
        FrameMaker::Nvidia(
            FrameGen::new(sdk, previous.view(sdk)?, current.view(sdk)?, out.view(sdk)?, quality, stream.clone())
                .with_context(|| format!("starting frame generation at {w}x{h}"))?,
        )
    };
    Ok(FrameGenPass { key, maker, previous, current, out, at: None, variable: false })
}

/// The flow hardware's grid and effort for our frame generation at `quality`: finer and
/// slower the higher (1080p, both ways, on an RTX 5070 Ti: 1.5 ms at Low, 3.5 at Medium, 9
/// at High). Grids the GPU hasn't (RTX 20's are 4 only) give way to 4.
fn own_frame_gen_flow(cuda: &'static Cuda, quality: FrameGenQuality) -> (u32, Effort) {
    let (grid, effort) = match quality {
        FrameGenQuality::Low => (4, Effort::Fast),
        FrameGenQuality::Medium => (4, Effort::Slow),
        FrameGenQuality::High => (2, Effort::Slow),
    };
    let has = sharpsight_cuda::oflow::caps(cuda).is_ok_and(|c| c.grids.contains(&grid));
    (if has { grid } else { 4 }, effort)
}

fn build_chain(sdk: &'static Sdk, stream: &Arc<Stream>, rgba: &Plane, key: ChainKey, e: &Enhance) -> Result<Chain> {
    let cuda = sdk.cuda;
    let (w, h) = key.source;
    let restore = match e.restore.mode() {
        Some(mode) => {
            let out = Plane::with_pixel(cuda, w, h, rgba.pixel)?;
            let sr = SuperRes::new(sdk, rgba.view(sdk)?, out.view(sdk)?, mode, e.restore.strength, stream.clone())
                .with_context(|| format!("starting {}", mode_label(mode)))?;
            Some((sr, out))
        }
        None => None,
    };
    let upscale = match key.upscale {
        Some((ow, oh)) => {
            let input = restore.as_ref().map_or(rgba, |(_, p)| p);
            let out = Plane::with_pixel(cuda, ow, oh, input.pixel)?;
            let mode = e.upscale.mode();
            let sr = SuperRes::new(sdk, input.view(sdk)?, out.view(sdk)?, mode, e.upscale.strength, stream.clone())
                .with_context(|| format!("starting {} at {ow}x{oh}", mode_label(mode)))?;
            Some((sr, out))
        }
        None => None,
    };
    let residual = match (&upscale, rgba.pixel) {
        (Some(_), Pixel::Rgba8 | Pixel::Rgb10a2) => {
            Some(DeviceBuffer::rows(cuda, sharpsight_cuda::kernels::Kernels::residual_row_bytes(w), h as usize)?)
        }
        _ => None,
    };
    Ok(Chain { key, restore, upscale, residual })
}

/// "BT.2020 PQ (peak 1000 nits), shown as BT.709 SDR, tone mapped from 1000 to 203 nits".
fn describe_colour(c: &sharpsight_cuda::kernels::Colours, t: &Target, stage: Option<&ColourStage>) -> String {
    let source = match c.transfer {
        Transfer::Pq => format!("{} PQ (peak {:.0} nits)", c.primaries.name(), c.peak),
        tf => format!("{} {}", c.primaries.name(), tf.name()),
    };
    let Some(s) = stage else {
        return if t.transfer == Some(Transfer::Pq) {
            format!("{source}, shown as it is in HDR")
        } else {
            format!("{source}, shown as it is")
        };
    };
    let shown = match s.out_tf {
        Transfer::Pq => "HDR (PQ, for VSR)".to_string(),
        Transfer::Linear => "HDR (scRGB)".to_string(),
        tf if t.transfer.is_none() => {
            if c.transfer.is_hdr() {
                "SDR".to_string()
            } else {
                tf.name().to_string()
            }
        }
        tf => tf.name().to_string(),
    };
    let how = match s.tone_map {
        Some((from, to)) => format!(", tone mapped from {from:.0} to {to:.0} nits"),
        None if c.transfer.is_hdr() => ", clipped".to_string(),
        None => String::new(),
    };
    format!("{source}, shown as {} {shown}{how}", t.primaries.name())
}

pub fn mode_label(m: Mode) -> String {
    let level = |l: sharpsight_vfx::Level| format!("{l:?}");
    match m {
        Mode::Bicubic => "Bicubic".into(),
        Mode::Standard(l) => format!("VSR Standard {}", level(l)),
        Mode::HighBitrate(l) => format!("VSR High bitrate {}", level(l)),
        Mode::Streaming(l) => format!("VSR Streaming {}", level(l)),
        Mode::Denoise(l) => format!("Denoise {}", level(l)),
        Mode::Deblur(l) => format!("Deblur {}", level(l)),
    }
}

/// Copies `plane` out for the display: into memory shared with it (`share`, dropped if
/// that fails), or else system memory. `reuse` is a previous frame's, kept if it fits.
pub fn read_back(
    cuda: &'static Cuda,
    stream: &Stream,
    plane: &Plane,
    reuse: Option<Rgba>,
    share: &mut Option<Arc<Sharer>>,
) -> Result<Rgba> {
    let row = plane.width as usize * plane.pixel.bytes();
    // The display copies from buffers in rows a multiple of 256 bytes.
    let pitch = if share.is_some() { row.next_multiple_of(256) } else { row };
    let len = pitch * plane.height as usize;
    let fits = |r: &Rgba| r.pixels.len() >= len && matches!(r.pixels, Store::Shared(_)) == share.is_some();
    let mut out = match reuse {
        Some(r) if fits(&r) => r,
        _ => {
            let shared = match share.as_ref().map(|s| s.buffer(len)) {
                Some(Ok(b)) => Some(Store::Shared(b)),
                Some(Err(e)) => {
                    log::warn!("frames go to the display through system memory: {e:#}");
                    *share = None;
                    return read_back(cuda, stream, plane, None, share);
                }
                None => None,
            };
            let pixels = match shared {
                Some(p) => p,
                None => Store::Host(PinnedBuffer::new(cuda, len)?),
            };
            Rgba { width: 0, height: 0, pitch, pixel: Pixel::Rgba8, encoding: Encoding::Gamma, pixels }
        }
    };
    (out.width, out.height, out.pitch, out.pixel) = (plane.width, plane.height, pitch, plane.pixel);
    let copy = Copy2d {
        src: plane.buf.mem(plane.pitch),
        dst: out.pixels.mem(pitch),
        row_bytes: row,
        rows: plane.height as usize,
    };
    // SAFETY: our buffers, both big enough; the caller syncs the stream before reading.
    unsafe { copy.enqueue(stream)? };
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supersampling_goes_to_the_next_whole_multiple() {
        // 1080p on a 1440p screen: made at 4K, shrunk to fit.
        assert_eq!(supersample((1920, 1080), (2560, 1440)), Some((3840, 2160)));
        // 720p in 1080p: made at 1440p.
        assert_eq!(supersample((1280, 720), (1920, 1080)), Some((2560, 1440)));
        // Shown at 2x already, or not enlarged: as Fit.
        assert_eq!(supersample((1920, 1080), (3840, 2160)), None);
        assert_eq!(supersample((3840, 2160), (1920, 1080)), None);
        // 1440p on a 4K screen would be 5K: as Fit.
        assert_eq!(supersample((2560, 1440), (3840, 2160)), None);
        let e = Enhance { output: OutputSize::Supersample, ..Enhance::default() };
        assert_eq!(upscale_size(&e, (1920, 1080), (2560, 1440)), Some((3840, 2160)));
        assert_eq!(upscale_size(&e, (2560, 1440), (3840, 2160)), Some((3840, 2160)));
    }

    #[test]
    fn film_on_60_hz_goes_on_an_even_grid() {
        let fps = 24.0;
        let gap = 1.0 / fps;
        // Over five frames (a fifth of a second), twelve pictures shown, a sixtieth apart:
        // the frames at 0, 2/24 and 4/24 are on the grid; those at 1/24 and 3/24 aren't.
        let mut shown = Vec::new();
        for i in 0..5 {
            let b = i as f64 * gap;
            let (ts, real) = between_times(b, gap, 60.0, fps, true, 20);
            shown.extend(ts.iter().map(|t| b + gap * t));
            if real {
                shown.push(b + gap);
            }
        }
        assert_eq!(shown.len(), 12);
        for (k, t) in shown.iter().enumerate() {
            assert!((t - (k + 1) as f64 / 60.0).abs() < 1e-9, "{k}: {t}");
        }
        // A whole multiple: even over each gap, every frame shown.
        let (ts, real) = between_times(0.0, 1.0 / 30.0, 60.0, 30.0, true, 20);
        assert_eq!((ts, real), (vec![0.5], true));
    }

    #[test]
    fn a_gpu_slowed_down_is_made_again_once() {
        let mut w = Slowdown::default();
        let t0 = w.since;
        let mut remade = Vec::new();
        // 60 frames a second: 3 ms each for 10 s, then 150 ms (with 16.7 to keep up).
        for i in 0..60 * 30 {
            let at = t0 + Duration::from_secs_f64(i as f64 / 60.0);
            let ms = if i < 60 * 10 { 3.0 } else { 150.0 };
            if w.note(ms, 16.7, at) {
                remade.push(i / 60);
            }
        }
        // Three seconds or so after it slowed (where its seconds fall), and not again.
        assert!(remade.len() == 1 && (12..=13).contains(&remade[0]), "{remade:?}");

        // Slower but still keeping up (heavier settings, say): left be.
        let mut w = Slowdown::default();
        let t0 = w.since;
        let hit = (0..60 * 20).any(|i| {
            let at = t0 + Duration::from_secs_f64(i as f64 / 60.0);
            w.note(if i < 60 * 8 { 2.0 } else { 12.0 }, 16.7, at)
        });
        assert!(!hit);
    }

    #[test]
    fn a_variable_frame_rate_goes_on_the_refresh_grid() {
        // Averaging 30 fps on 60 Hz (a whole two), but with gaps from 20 to 200 ms: every
        // picture lands on a refresh, not spread over each gap.
        let gaps = [0.02, 0.05, 0.033, 0.2, 0.041, 0.1, 0.017];
        let mut b = 0.0;
        let mut shown = Vec::new();
        for gap in gaps {
            let (ts, real) = between_times(b, gap, 60.0, 30.0, false, 20);
            shown.extend(ts.iter().map(|t| b + gap * t));
            if real {
                shown.push(b + gap);
            }
            b += gap;
        }
        for t in &shown {
            let k = t * 60.0;
            assert!((k - k.round()).abs() < 0.2 + 1e-9, "{t} is off the grid");
        }
        // And every refresh from the first to the last has its picture.
        let ks: Vec<i64> = shown.iter().map(|t| (t * 60.0).round() as i64).collect();
        assert!(ks.windows(2).all(|w| w[1] == w[0] + 1), "{ks:?}");

        // A long gap with room for few: on a grid of every third tick, evenly.
        let (ts, _) = between_times(0.0, 0.2, 60.0, 30.0, false, 4);
        assert_eq!(ts.len(), 3);
        let at: Vec<f64> = ts.iter().map(|t| t * 0.2 * 60.0).collect();
        for (i, k) in at.iter().enumerate() {
            assert!((k - 3.0 * (i + 1) as f64).abs() < 1e-9, "{at:?}");
        }
    }

    #[test]
    fn regions_go_on_chroma_s_grid() {
        use sharpsight_cuda::kernels::{ChromaLocation, YuvMatrix};
        let l = Layout {
            width: 1920,
            height: 1080,
            bytes: 1,
            bits: 8,
            msb_aligned: false,
            chroma_shift: (1, 1),
            interleaved: true,
            matrix: YuvMatrix::Bt709,
            full_range: false,
            chroma_location: ChromaLocation::Left,
            colours: Colours::default(),
        };
        assert_eq!(region_pixels(&l, [0.25, 0.25, 0.5, 0.5]), (480, 270, 960, 540));
        let (x, y, w, h) = region_pixels(&l, [0.1, 0.1, 0.333, 0.333]);
        assert!([x, y, w, h].iter().all(|v| v % 2 == 0), "{:?}", (x, y, w, h));
        // Kept on the picture, and not too small.
        assert_eq!(region_pixels(&l, [0.99, 0.99, 0.001, 0.5]), (1856, 540, 64, 540));
        let mut ptrs = [1000u64, 9000];
        offset_planes(&l, &mut ptrs, &[2048, 2048], 480, 270);
        assert_eq!(ptrs, [1000 + 270 * 2048 + 480, 9000 + 135 * 2048 + 480]);
    }

    #[test]
    fn cuts_are_found() {
        let a = vec![100u8; 576];
        let mut b = a.clone();
        // A little movement, or a fade's step: no cut.
        b[..100].fill(160);
        assert!(!is_cut(&a, &b));
        assert!(is_cut(&a, &vec![20u8; 576]));
    }

    #[test]
    fn in_betweens_fit_each_gap() {
        // Steady 24 fps at 120 Hz: five pictures a frame.
        assert_eq!(in_betweens(1.0 / 24.0, 120.0, 5), 5);
        // 59.94 at 120 Hz: two.
        assert_eq!(in_betweens(1001.0 / 60_000.0, 120.0, 3), 2);
        // A variable frame rate, averaging 36 fps (3x at 120 Hz): a 60 fps stretch gets two,
        // and a long gap no more than the average gets.
        assert_eq!(in_betweens(1.0 / 60.0, 120.0, 3), 2);
        assert_eq!(in_betweens(0.083, 120.0, 3), 3);
        // Gaps shorter than a refresh: none made.
        assert_eq!(in_betweens(0.004, 120.0, 3), 1);
    }

    #[test]
    fn shrinks_first_by_steps_when_shown_well_below_its_size() {
        let e = Enhance::default();
        // 4K in a 1080p window: half; in a 1440p one: three quarters; nearly full: not.
        assert_eq!(shrink_size(&e, (3840, 2160), (1920, 1080)), Some((1920, 1080)));
        assert_eq!(shrink_size(&e, (3840, 2160), (2560, 1440)), Some((2880, 1620)));
        assert_eq!(shrink_size(&e, (3840, 2160), (3000, 1688)), None);
        assert_eq!(shrink_size(&e, (3840, 2160), (900, 500)), Some((960, 540)));
        // A small window over 1080p: a quarter, never below 64.
        assert_eq!(shrink_size(&e, (1920, 1080), (300, 170)), Some((480, 270)));
        assert_eq!(shrink_size(&e, (200, 150), (40, 30)), Some((100, 74)));
        // Up to 1080p, either way up, VSR cleans up the whole picture rather than one shrunk
        // to 3/4 (on Windows); a half and smaller are still shrunk.
        if cfg!(not(target_os = "macos")) {
            assert_eq!(shrink_size(&e, (1080, 1920), (751, 1335)), None);
            assert_eq!(shrink_size(&e, (1920, 1080), (1335, 751)), None);
            assert_eq!(shrink_size(&e, (1080, 1920), (500, 900)), Some((540, 960)));
        }
        // Supersampling with Sharpsight's upscaler keeps the picture as it is.
        let mut s = Enhance::default();
        s.upscale.ours_supersample = Supersample::On;
        s.upscale.for_engine();
        assert_eq!(shrink_size(&s, (3840, 2160), (1920, 1080)), None);
        // On Auto, Sharpsight's upscaler supersamples video up to 1080p either way up (not
        // on Macs yet), so it isn't shrunk; 4K is.
        let mut a = Enhance::default();
        a.upscale.for_engine();
        let windows = cfg!(not(target_os = "macos"));
        assert_eq!(supersamples(&a, (1080, 1920)), windows);
        assert_eq!(supersamples(&a, (1920, 1080)), windows);
        assert!(!supersamples(&a, (3840, 2160)));
        assert_eq!(shrink_size(&a, (3840, 2160), (1920, 1080)), Some((1920, 1080)));
        a.upscale.ours_supersample = Supersample::Off;
        assert!(!supersamples(&a, (1080, 1920)));
    }

    #[test]
    fn upscales_when_bigger_else_keeps_the_size() {
        let e = Enhance::default();
        assert_eq!(upscale_size(&e, (1280, 720), (2560, 1440)), Some((2560, 1440)));
        // No bigger: VSR at the video's own size, unless it's bicubic.
        assert_eq!(upscale_size(&e, (1920, 1080), (1280, 720)), Some((1920, 1080)));
        assert_eq!(upscale_size(&e, (1280, 720), (1281, 721)), Some((1280, 720)));
        let mut b = e.clone();
        b.upscale.family = crate::settings::Family::Bicubic;
        assert_eq!(upscale_size(&b, (1920, 1080), (1280, 720)), None);
        // Sharpsight's upscaler, not upscaling: VSR still cleans up at the video's own size
        // (as it did before ours was the default), with the source type set for VSR.
        let mut o = Enhance::default();
        o.upscale.family = crate::settings::Family::HighBitrate;
        o.upscale.for_engine();
        assert_eq!(o.upscale.mode(), Mode::HighBitrate(sharpsight_vfx::Level::High));
        assert_eq!(upscale_size(&o, (1080, 1920), (1019, 1811)), Some((1080, 1920)));
        let mut n = Enhance::default();
        n.upscale.family = crate::settings::Family::Bicubic;
        n.upscale.for_engine();
        assert_eq!(upscale_size(&n, (1080, 1920), (1019, 1811)), None);
        let e = Enhance { output: OutputSize::Scale(2.0), ..Enhance::default() };
        assert_eq!(upscale_size(&e, (960, 540), (100, 100)), Some((1920, 1080)));
    }
}
