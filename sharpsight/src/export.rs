//! Exporting: a video played through the engine as fast as it'll go, with the enhancements
//! as they're set (and the sharpening and grain the display adds), encoded on the GPU's
//! encoder (NVENC) into a new file, the sound and subtitles copied as they are.
//!
//! A [`Job`] runs on a thread of its own ([`Running`]), saying how it's going in a
//! [`Progress`]; the window keeps a queue of them and runs one at a time.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sharpsight_cuda::kernels::{Kernels, Look, Yuv420};
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, Mem, PinnedBuffer, Stream};
use sharpsight_media::{Encoder, EncoderOptions, Media, Muxer, Packet, StreamKind};

use crate::engine::{self, Command, Encoding, EngineEvent, Pixel};
use crate::settings::{Deinterlace, Enhance, Family, FrameGenTarget, OutputSize};
use crate::source::{Source, ffmpeg::FfmpegSource};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Codec {
    H264,
    #[default]
    Hevc,
    Av1,
}

impl Codec {
    pub const ALL: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];

    pub fn label(self) -> &'static str {
        match self {
            Codec::H264 => "H.264",
            Codec::Hevc => "HEVC (H.265)",
            Codec::Av1 => "AV1",
        }
    }

    pub fn encoder(self) -> &'static str {
        match self {
            Codec::H264 => "h264_nvenc",
            Codec::Hevc => "hevc_nvenc",
            Codec::Av1 => "av1_nvenc",
        }
    }

    /// The widest picture it takes.
    fn widest(self) -> u32 {
        if self == Codec::H264 { 4096 } else { 8192 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Container {
    #[default]
    Mp4,
    Mkv,
}

impl Container {
    pub const ALL: [Container; 2] = [Container::Mp4, Container::Mkv];

    pub fn label(self) -> &'static str {
        match self {
            Container::Mp4 => "MP4",
            Container::Mkv => "MKV",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mkv => "mkv",
        }
    }

    fn format(self) -> &'static str {
        match self {
            Container::Mp4 => "mp4",
            Container::Mkv => "matroska",
        }
    }
}

/// How big the exported picture is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExportSize {
    /// The video's own size (enhanced, not enlarged).
    Video,
    /// Twice the video's size.
    Double,
    P1080,
    P1440,
    #[default]
    P2160,
}

impl ExportSize {
    pub const ALL: [ExportSize; 5] =
        [ExportSize::Video, ExportSize::Double, ExportSize::P1080, ExportSize::P1440, ExportSize::P2160];

    pub fn label(self) -> &'static str {
        match self {
            ExportSize::Video => "The video's own size",
            ExportSize::Double => "Twice the video's size",
            ExportSize::P1080 => "1080p",
            ExportSize::P1440 => "1440p",
            ExportSize::P2160 => "4K (2160p)",
        }
    }
}

/// The exported frame rate: the video's, or more by frame generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ExportRate {
    #[default]
    Video,
    Double,
    Fps60,
    Fps120,
}

impl ExportRate {
    pub const ALL: [ExportRate; 4] = [ExportRate::Video, ExportRate::Double, ExportRate::Fps60, ExportRate::Fps120];

    pub fn label(self) -> &'static str {
        match self {
            ExportRate::Video => "The video's own",
            ExportRate::Double => "Twice the video's (frame generation)",
            ExportRate::Fps60 => "60 fps (frame generation)",
            ExportRate::Fps120 => "120 fps (frame generation)",
        }
    }

    /// The rate wanted, for a video of `fps`; None for the video's own.
    fn wanted(self, fps: f64) -> Option<f64> {
        match self {
            ExportRate::Video => None,
            ExportRate::Double => Some(fps * 2.0),
            ExportRate::Fps60 => Some(60.0),
            ExportRate::Fps120 => Some(120.0),
        }
    }
}

/// The export window's choices (kept in the settings).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportSettings {
    pub codec: Codec,
    /// Constant quality (NVENC's CQ: lower is better and bigger), else `mbps`.
    pub constant_quality: bool,
    pub quality: u32,
    pub mbps: f32,
    /// NVENC's preset, 1 (fastest) to 7 (best).
    pub preset: u8,
    pub ten_bit: bool,
    pub size: ExportSize,
    pub rate: ExportRate,
    /// HDR video exported as HDR10 (else made SDR, as an SDR display shows it).
    pub keep_hdr: bool,
    pub audio: bool,
    pub subtitles: bool,
    pub container: Container,
    /// Where exports go; None for the videos folder's "Sharpsight".
    pub folder: Option<PathBuf>,
}

impl Default for ExportSettings {
    fn default() -> Self {
        Self {
            codec: Codec::Hevc,
            constant_quality: true,
            quality: 23,
            mbps: 40.0,
            preset: 5,
            ten_bit: true,
            size: ExportSize::P2160,
            rate: ExportRate::Video,
            keep_hdr: true,
            audio: true,
            subtitles: true,
            container: Container::Mp4,
            folder: None,
        }
    }
}

impl ExportSettings {
    pub fn folder(&self) -> PathBuf {
        self.folder.clone().unwrap_or_else(default_folder)
    }
}

/// The videos folder's "Sharpsight".
pub fn default_folder() -> PathBuf {
    if let Some(d) = std::env::var_os("SHARPSIGHT_EXPORTS") {
        return PathBuf::from(d);
    }
    #[cfg(windows)]
    let videos = std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("Videos"));
    #[cfg(not(windows))]
    let videos = std::env::var_os("XDG_VIDEOS_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Videos")));
    videos.unwrap_or_else(std::env::temp_dir).join("Sharpsight")
}

/// A name in `folder` for `input`'s export that's not taken (by a file, or by `taken`).
pub fn output_for(
    input: &Path,
    folder: &Path,
    container: Container,
    trimmed: bool,
    taken: impl Fn(&Path) -> bool,
) -> PathBuf {
    let stem = input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    let tag = if trimmed { "Sharpsight, part" } else { "Sharpsight" };
    let ext = container.extension();
    let mut path = folder.join(format!("{stem} ({tag}).{ext}"));
    let mut n = 2;
    while path.exists() || taken(&path) {
        path = folder.join(format!("{stem} ({tag} {n}).{ext}"));
        n += 1;
    }
    path
}

/// Opens a folder in the system's file manager (on Windows, with `select` picked in it).
pub fn open_folder(folder: &Path, select: Option<&Path>) {
    let _ = std::fs::create_dir_all(folder);
    #[cfg(windows)]
    let r = {
        let mut c = std::process::Command::new("explorer.exe");
        match select.filter(|p| p.exists()) {
            Some(p) => c.arg(format!("/select,{}", p.display())),
            None => c.arg(folder),
        };
        c.spawn()
    };
    #[cfg(not(windows))]
    let r = {
        let _ = select;
        std::process::Command::new("xdg-open").arg(folder).spawn()
    };
    if let Err(e) = r {
        log::warn!("opening a folder: {e}");
    }
}

/// An export in the queue, as the panel shows it.
#[derive(Debug, Clone)]
pub struct Row {
    pub name: String,
    pub part: Option<String>,
    pub output: PathBuf,
    pub progress: Progress,
}

/// Exports waiting, running (one at a time: they share the GPU) and done.
#[derive(Default)]
pub struct Queue {
    jobs: Vec<(Job, Option<Running>, Progress)>,
}

impl Queue {
    /// Adds `job`, with an output name no other job has.
    pub fn push(&mut self, mut job: Job) {
        let folder = job.output.parent().map(Path::to_path_buf).unwrap_or_default();
        let trimmed = job.from.is_some() || job.to.is_some();
        let outputs: Vec<PathBuf> = self.jobs.iter().map(|j| j.0.output.clone()).collect();
        job.output =
            output_for(&job.input, &folder, job.settings.container, trimmed, |p| outputs.iter().any(|o| o == p));
        self.jobs.push((job, None, Progress::default()));
    }

    /// Starts the next job when none's running, and takes in how they're going. True while
    /// any's running.
    pub fn pump(&mut self, wake: &std::sync::Arc<dyn Fn() + Send + Sync>) -> bool {
        for (_, running, last) in &mut self.jobs {
            if let Some(r) = running {
                *last = r.progress();
                if last.state.over() {
                    *running = None;
                }
            }
        }
        let busy = self.jobs.iter().any(|j| j.1.is_some());
        if !busy && let Some(j) = self.jobs.iter_mut().find(|j| j.2.state == State::Waiting) {
            let w = wake.clone();
            j.1 = Some(Running::start(j.0.clone(), move || w()));
            j.2.state = State::Starting;
            return true;
        }
        busy
    }

    pub fn rows(&self) -> Vec<Row> {
        self.jobs
            .iter()
            .map(|(job, _, p)| Row {
                name: job
                    .input
                    .file_name()
                    .map_or_else(|| job.input.display().to_string(), |n| n.to_string_lossy().into_owned()),
                part: job.part(),
                output: job.output.clone(),
                progress: p.clone(),
            })
            .collect()
    }

    /// Stops a job (running or waiting); it stays in the list, cancelled.
    pub fn cancel(&mut self, i: usize) {
        if let Some((_, running, last)) = self.jobs.get_mut(i) {
            match running.take() {
                // Dropping it waits for it to stop, and removes what it wrote.
                Some(r) => {
                    r.cancel();
                    drop(r);
                    last.state = State::Cancelled;
                }
                None if !last.state.over() => last.state = State::Cancelled,
                None => {}
            }
        }
    }

    /// Puts a failed or cancelled job back in the queue, as it was set up (its output named
    /// afresh, in case the name's been taken since).
    pub fn retry(&mut self, i: usize) {
        if !self.jobs.get(i).is_some_and(|j| matches!(j.2.state, State::Failed(_) | State::Cancelled)) {
            return;
        }
        let (mut job, _, _) = self.jobs.remove(i);
        let folder = job.output.parent().map(Path::to_path_buf).unwrap_or_default();
        let trimmed = job.from.is_some() || job.to.is_some();
        let outputs: Vec<PathBuf> = self.jobs.iter().map(|j| j.0.output.clone()).collect();
        job.output =
            output_for(&job.input, &folder, job.settings.container, trimmed, |p| outputs.iter().any(|o| o == p));
        self.jobs.insert(i, (job, None, Progress::default()));
    }

    pub fn remove(&mut self, i: usize) {
        if i < self.jobs.len() {
            self.cancel(i);
            self.jobs.remove(i);
        }
    }

    pub fn clear_finished(&mut self) {
        self.jobs.retain(|j| !j.2.state.over());
    }

    /// Exports running or waiting.
    pub fn busy(&self) -> bool {
        self.jobs.iter().any(|j| !j.2.state.over())
    }
}

/// One video to export.
#[derive(Debug, Clone)]
pub struct Job {
    pub input: PathBuf,
    pub output: PathBuf,
    pub settings: ExportSettings,
    pub enhance: Enhance,
    pub deinterlace: Deinterlace,
    /// The part of the picture kept (left, top, width, height as fractions), or all of it.
    pub region: Option<[f32; 4]>,
    /// From and to (seconds from the start): None for the start, or the end.
    pub from: Option<f64>,
    pub to: Option<f64>,
}

impl Job {
    /// "0:12 to 1:30" for a part, or None for all of it.
    pub fn part(&self) -> Option<String> {
        if self.from.is_none() && self.to.is_none() {
            return None;
        }
        let t = |s: Option<f64>, or: &str| s.map_or(or.to_string(), clock);
        Some(format!("{} to {}", t(self.from, "the start"), t(self.to, "the end")))
    }
}

/// "1:02:03" or "2:03".
pub fn clock(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum State {
    #[default]
    Waiting,
    /// Opening the file, starting the engine (VSR's first frames take a while).
    Starting,
    Running,
    Done,
    Failed(String),
    Cancelled,
}

impl State {
    pub fn over(&self) -> bool {
        matches!(self, State::Done | State::Failed(_) | State::Cancelled)
    }
}

/// How a job's going.
#[derive(Debug, Clone, Default)]
pub struct Progress {
    pub state: State,
    pub frames: u64,
    /// Seconds of video done, of how many.
    pub done: f64,
    pub total: f64,
    /// Frames encoded a second (lately).
    pub fps: f64,
    pub bytes: u64,
    pub elapsed: f64,
    /// The picture's size and frame rate, once known.
    pub size: Option<(u32, u32)>,
    pub rate: f64,
    /// Anything the user should know (streams the container couldn't hold, say).
    pub notes: Vec<String>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        if self.total > 0.0 { (self.done / self.total).clamp(0.0, 1.0) as f32 } else { 0.0 }
    }

    /// Seconds left, from how fast it's gone.
    pub fn eta(&self) -> Option<f64> {
        (self.state == State::Running && self.done > 0.5 && self.elapsed > 2.0)
            .then(|| (self.total - self.done).max(0.0) * self.elapsed / self.done)
    }
}

/// A job running.
pub struct Running {
    pub progress: Arc<Mutex<Progress>>,
    cancel: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Running {
    /// Starts `job`; `wake` is called whenever there's progress to show.
    pub fn start(job: Job, wake: impl Fn() + Send + 'static) -> Self {
        let progress = Arc::new(Mutex::new(Progress { state: State::Starting, ..Default::default() }));
        let cancel = Arc::new(AtomicBool::new(false));
        let (p, c) = (progress.clone(), cancel.clone());
        let thread = std::thread::Builder::new()
            .name("export".into())
            .spawn(move || {
                let started = Instant::now();
                let result = run(&job, &p, &c, &wake);
                let mut g = p.lock().unwrap();
                g.elapsed = started.elapsed().as_secs_f64();
                g.state = match result {
                    Ok(true) => State::Done,
                    Ok(false) => State::Cancelled,
                    Err(e) => {
                        log::warn!("export failed: {e:#}");
                        State::Failed(format!("{e:#}"))
                    }
                };
                if g.state != State::Done {
                    // What's there isn't a whole file.
                    let _ = std::fs::remove_file(&job.output);
                }
                drop(g);
                wake();
            })
            .expect("a thread");
        Self { progress, cancel, thread: Some(thread) }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn progress(&self) -> Progress {
        self.progress.lock().unwrap().clone()
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.cancel();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// A frame rate as a fraction: 24000/1001 for 23.976.
pub fn rational(fps: f64) -> (i32, i32) {
    let ntsc = fps * 1.001;
    if (ntsc - ntsc.round()).abs() < 0.002 && (fps - fps.round()).abs() > 0.01 {
        return ((ntsc.round() as i32) * 1000, 1001);
    }
    if (fps - fps.round()).abs() < 0.002 {
        return (fps.round().max(1.0) as i32, 1);
    }
    ((fps * 1000.0).round() as i32, 1000)
}

/// The size to ask the engine for (it fits the picture in it), for a picture `w` by `h`
/// shown at `aspect` (width over height, upright as stored), `turns` quarter turns.
fn target_size(size: ExportSize, h: u32, aspect: f64, turns: u32) -> (u32, u32) {
    let (sw, sh) = ((h as f64 * aspect).round().max(2.0), h as f64);
    let upright_h = if turns % 2 == 1 { sw } else { sh };
    let scale = match size {
        // At its shown shape (anamorphic video widened, not squeezed).
        ExportSize::Video => 1.0,
        ExportSize::Double => 2.0,
        ExportSize::P1080 => 1080.0 / upright_h,
        ExportSize::P1440 => 1440.0 / upright_h,
        ExportSize::P2160 => 2160.0 / upright_h,
    };
    let even = |v: f64| ((v / 2.0).round() * 2.0).max(16.0) as u32;
    (even(sw * scale), even(sh * scale))
}

/// Exports `job`: true when it got to the end, false when it was cancelled.
fn run(job: &Job, progress: &Mutex<Progress>, cancel: &AtomicBool, wake: &dyn Fn()) -> Result<bool> {
    let mut settings = job.settings.clone();
    // NVIDIA's H.264 encoder is 8-bit only (so SDR only).
    let h264_hdr = settings.codec == Codec::H264 && settings.keep_hdr;
    if settings.codec == Codec::H264 {
        settings.ten_bit = false;
        settings.keep_hdr = false;
    }
    let s = &settings;
    if let Some(parent) = job.output.parent() {
        std::fs::create_dir_all(parent).with_context(|| "making the folder to export to")?;
    }
    let (source, _demuxer) = FfmpegSource::open(&job.input)?;
    let info = source.info();
    let fps = if info.fps.is_finite() && info.fps > 1.0 { info.fps } else { 30.0 };
    let duration = info.duration.unwrap_or(0.0);
    let from = job.from.unwrap_or(0.0).max(0.0);
    let to = job.to.filter(|&t| t > from).unwrap_or(if duration > 0.0 { duration } else { f64::INFINITY });
    {
        let mut p = progress.lock().unwrap();
        p.total = if to.is_finite() { to - from } else { 0.0 };
    }

    // The picture's shape, cropped as asked.
    let region = job.region.unwrap_or([0.0, 0.0, 1.0, 1.0]);
    let rh = (info.height as f64 * region[3] as f64).max(2.0);
    let aspect = info.aspect * (region[2] as f64 / region[3] as f64);
    let (tw, th) = target_size(s.size, rh.round() as u32, aspect, info.turns);
    if tw > s.codec.widest() || th > s.codec.widest() {
        bail!(
            "{} takes pictures up to {} wide: pick a smaller size, or HEVC or AV1",
            s.codec.label(),
            s.codec.widest()
        );
    }

    let mut enhance = job.enhance.clone();
    if enhance.upscale.family == Family::Auto {
        enhance.upscale.family = Family::guess(&info.codec_name, info.bits_per_pixel).0;
    }
    enhance.upscale.for_engine();
    // Auto's for keeping up with a display; an export takes as long as it takes.
    enhance.auto = false;
    enhance.output = OutputSize::Fit;
    // RTX HDR makes SDR video HDR for an HDR display: an export of SDR stays SDR.
    enhance.hdr.enabled = false;
    let wanted = s.rate.wanted(fps).filter(|&r| r > fps * 1.05);
    enhance.frame_gen.enabled = wanted.is_some();
    enhance.frame_gen.target = FrameGenTarget::Display;
    let most = if (tw as u64) * (th as u64) > 2560 * 1440 { 10 } else { 20 };
    let rate = wanted.and_then(|r| enhance.frame_gen.rate(fps, r, 1.0, most)).unwrap_or(fps);
    let rate_exact = rational(rate).0 as f64 / rational(rate).1 as f64;
    log::info!(
        "exporting: {}x{} to {tw}x{th}, {fps:.3} fps to {rate_exact:.3}, {} {}",
        info.width,
        info.height,
        s.codec.encoder(),
        if s.constant_quality { format!("CQ {}", s.quality) } else { format!("{} Mb/s", s.mbps) }
    );

    let engine = engine::start(Box::new(source), enhance.clone(), Some((tw, th)), None, || {});
    engine.send(Command::Screen(engine::Screen {
        hdr: s.keep_hdr.then_some((10000.0, 203.0)),
        tone_map: false,
        measure: false,
        refresh_hz: wanted.unwrap_or(60.0),
        speed: 1.0,
        ..Default::default()
    }));
    engine.send(Command::Deinterlace(job.deinterlace));
    if job.region.is_some() {
        engine.send(Command::Region(job.region));
    }
    // Frames made before the settings above got there are stale: a seek after them, even
    // to the start, marks those made since.
    let serial = 1;
    engine.send(Command::Seek { secs: from, serial, before: None });
    engine.send(Command::Play(true));

    // The sound and subtitles, read from the file again, as they are.
    let mut copy = Copier::open(&job.input, s, from, to)?;

    let mut out: Option<Output> = None;
    let started = Instant::now();
    let mut last_pts = -1i64;
    let mut first_pts: Option<f64> = None;
    let mut frames = 0u64;
    let mut recent: std::collections::VecDeque<(Instant, u64)> = Default::default();
    let mut last_wake = Instant::now();
    let mut prep: Option<Prep> = None;
    let half_frame = 0.5 / rate_exact;
    let mut quiet_since = Instant::now();
    // Seconds spent on the look, encoding, and waiting for the engine.
    let mut times = [0f64; 3];
    let mut waited = Instant::now();
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let ev = match engine.events.recv_timeout(Duration::from_millis(100)) {
            Ok(ev) => ev,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                // VSR's first frames can take a while to set up; nothing for minutes isn't that.
                if quiet_since.elapsed() > Duration::from_secs(180) {
                    bail!("the engine stopped sending frames");
                }
                continue;
            }
            Err(_) => bail!("the engine stopped"),
        };
        quiet_since = Instant::now();
        let o = match ev {
            EngineEvent::Frame(o) => o,
            EngineEvent::End { serial: s } if s == serial => break,
            EngineEvent::End { .. } => continue,
            EngineEvent::Error(e) => bail!("{e}"),
        };
        let o = *o;
        let skip = o.serial != serial || o.hidden || o.pts < from - half_frame;
        if !skip && o.pts >= to - half_frame {
            let _ = engine.free.send(o.slot);
            break;
        }
        if skip {
            let _ = engine.free.send(o.slot);
            continue;
        }
        let Some(e) = o.slot.enhanced.as_ref() else {
            let _ = engine.free.send(o.slot);
            continue;
        };
        let Some(bytes) = e.pixels.host() else { bail!("the engine's frames aren't in system memory") };
        let hdr = match e.encoding {
            Encoding::Pq => true,
            Encoding::Gamma | Encoding::Srgb => false,
            Encoding::ScRgb => bail!("HDR can be exported as HDR only through VSR: turn on upscaling, or Keep HDR off"),
        };
        let (w, h) = (e.width & !1, e.height & !1);
        let format = match e.pixel {
            Pixel::Rgba8 => 0,
            Pixel::Rgb10a2 => 1,
            Pixel::RgbaF16 => 2,
        };
        if out.is_none() {
            // Deinterlacing at the field rate makes twice the frames.
            let made = if wanted.is_some() { rate } else { o.info.rate.unwrap_or(fps) };
            let o2 = Output::open(job, s, (w, h), rational(made), hdr, info.turns, &mut copy)?;
            let mut p = progress.lock().unwrap();
            p.state = State::Running;
            p.size = Some((w, h));
            p.rate = made;
            p.notes.extend(copy.notes.iter().cloned());
            if h264_hdr && o.info.hdr_source {
                p.notes.push("H.264 is 8-bit here, so the HDR is tone mapped to SDR (HEVC or AV1 keep it)".into());
            }
            out = Some(o2);
        }
        let Some(dst) = out.as_mut() else { unreachable!() };
        if (w, h) != dst.size {
            bail!("the picture changed size part-way, from {}x{} to {w}x{h}", dst.size.0, dst.size.1);
        }
        let t0 = Instant::now();
        let look = Look {
            sharpen: if enhance.enabled { job.enhance.sharpen } else { 0.0 },
            grain: if enhance.enabled { job.enhance.grain } else { 0.0 },
            seed: (o.pts * 1000.0).round() as i64 as u32,
        };
        if prep.as_ref().is_none_or(|p: &Prep| (p.width, p.height) != (w, h)) {
            prep = Some(Prep::new(w, h, e.width as usize * if format == 2 { 8 } else { 4 }, s.ten_bit || hdr)?);
        }
        let Some(gpu) = prep.as_mut() else { unreachable!() };
        let (y, uv, plane_pitch) = gpu.run(bytes, e.pitch, format, look, hdr)?;
        // Timed from the first frame kept (it may be a little before `from`, which isn't on
        // a frame), so the first isn't squashed against the second.
        let base = *first_pts.get_or_insert(o.pts.min(from));
        let mut pts = ((o.pts - base) * TICKS as f64).round() as i64;
        if pts <= last_pts {
            pts = last_pts + 1;
        }
        last_pts = pts;
        let t1 = Instant::now();
        dst.encoder.send_yuv(y, plane_pitch, uv, plane_pitch, h, pts)?;
        let _ = engine.free.send(o.slot);
        dst.drain()?;
        let t2 = Instant::now();
        times[0] += t1.duration_since(t0).as_secs_f64();
        times[1] += t2.duration_since(t1).as_secs_f64();
        times[2] += t0.duration_since(waited).as_secs_f64();
        frames += 1;
        let done = o.pts - from;
        copy.write_until(&mut dst.muxer, o.pts + 0.5)?;
        waited = Instant::now();
        if frames.is_multiple_of(100) {
            log::debug!(
                "export: {frames} frames; ms a frame: gpu {:.1}, encode {:.1}, waiting {:.1}",
                times[0] * 10.0,
                times[1] * 10.0,
                times[2] * 10.0
            );
            times = [0.0; 3];
        }

        let now = Instant::now();
        recent.push_back((now, frames));
        while recent.len() > 2 && now.duration_since(recent[0].0) > Duration::from_secs(3) {
            recent.pop_front();
        }
        if last_wake.elapsed() > Duration::from_millis(250) {
            last_wake = now;
            let mut p = progress.lock().unwrap();
            p.frames = frames;
            p.done = done.max(0.0);
            p.elapsed = started.elapsed().as_secs_f64();
            p.bytes = dst.muxer.bytes();
            if let (Some(a), Some(b)) = (recent.front(), recent.back()) {
                let t = b.0.duration_since(a.0).as_secs_f64();
                if t > 0.2 {
                    p.fps = (b.1 - a.1) as f64 / t;
                }
            }
            drop(p);
            wake();
        }
    }
    let Some(mut dst) = out else { bail!("the engine made no frames to export") };
    dst.encoder.finish()?;
    dst.drain()?;
    copy.write_until(&mut dst.muxer, f64::INFINITY)?;
    dst.muxer.finish()?;
    let written = dst.muxer.bytes();
    drop(dst);
    let mut p = progress.lock().unwrap();
    p.frames = frames;
    p.done = p.total.max(0.0);
    p.bytes = std::fs::metadata(&job.output).map_or(written, |m| m.len());
    log::info!("exported {frames} frames in {:.1} s", started.elapsed().as_secs_f64());
    Ok(true)
}

/// The exported pictures' timestamps' time base, 1/TICKS s: they're the engine's times
/// (a frame rate can change part-way, as deinterlacing finds film or video).
const TICKS: i32 = 90_000;

struct Output {
    encoder: Encoder,
    muxer: Muxer,
    video: usize,
    size: (u32, u32),
}

impl Output {
    fn open(
        job: &Job,
        s: &ExportSettings,
        size: (u32, u32),
        rate: (i32, i32),
        hdr: bool,
        turns: u32,
        copy: &mut Copier,
    ) -> Result<Self> {
        let mut muxer = Muxer::create(&job.output, Some(s.container.format())).context("creating the file")?;
        let fps = rate.0 as f64 / rate.1 as f64;
        let opts = EncoderOptions {
            codec: s.codec.encoder().into(),
            width: size.0,
            height: size.1,
            rate,
            time_base: (1, TICKS),
            ten_bit: s.ten_bit || hdr,
            hdr,
            quality: s.constant_quality.then_some(s.quality.clamp(1, 51)),
            bitrate: (s.mbps.max(0.5) as f64 * 1e6) as u64,
            preset: format!("p{}", s.preset.clamp(1, 7)),
            gop: (fps * 2.0).round().max(1.0) as u32,
        };
        let encoder = Encoder::new(&opts, muxer.global_header())
            .context("starting NVIDIA's encoder (an older card may not take this codec, size or bit depth)")?;
        let video = muxer.add_video(&encoder, turns)?;
        copy.add_streams(&mut muxer)?;
        muxer.start().context("starting the file")?;
        Ok(Self { encoder, muxer, video, size })
    }

    fn drain(&mut self) -> Result<()> {
        while let Some(p) = self.encoder.receive()? {
            self.muxer.write(self.video, &p, 0.0)?;
        }
        Ok(())
    }
}

/// The streams copied as they are, read from the file alongside the engine's reading.
struct Copier {
    media: Media,
    /// Each copied stream's index in the file out, by its index in the file in.
    map: Vec<Option<usize>>,
    wanted: Vec<usize>,
    chapters: bool,
    /// The file's own time of `from` and `to`.
    from: f64,
    to: f64,
    next: Option<Packet>,
    ended: bool,
    notes: Vec<String>,
}

impl Copier {
    fn open(path: &Path, s: &ExportSettings, from: f64, to: f64) -> Result<Self> {
        let mut media = Media::open(path)?;
        let start = media.info().start_time.unwrap_or(0.0);
        let info = media.info().clone();
        let attachments: Vec<usize> = info.attachments.iter().map(|a| a.stream).collect();
        let wanted = info
            .streams
            .iter()
            .filter(|st| match st.kind {
                StreamKind::Audio => s.audio,
                StreamKind::Subtitle => s.subtitles,
                StreamKind::Other => s.subtitles && attachments.contains(&st.index),
                StreamKind::Video => false,
            })
            .map(|st| st.index)
            .collect::<Vec<_>>();
        if from > 0.0 && !wanted.is_empty() {
            media.seek(from + start)?;
        }
        let ended = wanted.is_empty();
        Ok(Self {
            media,
            map: vec![None; info.streams.len()],
            wanted,
            chapters: true,
            from: from + start,
            to: to + start,
            next: None,
            ended,
            notes: Vec::new(),
        })
    }

    fn add_streams(&mut self, muxer: &mut Muxer) -> Result<()> {
        let mut skipped = (0, 0);
        for &i in &self.wanted {
            match muxer.add_copy(&self.media, i)? {
                Some(o) => self.map[i] = Some(o),
                None => match self.media.info().streams[i].kind {
                    StreamKind::Audio => skipped.0 += 1,
                    StreamKind::Subtitle => skipped.1 += 1,
                    _ => {}
                },
            }
        }
        if skipped.0 > 0 {
            self.notes.push(format!("{} sound track(s) left out: MP4 can't hold them (MKV can)", skipped.0));
        }
        if skipped.1 > 0 {
            self.notes.push(format!("{} subtitle track(s) left out: MP4 can't hold them (MKV can)", skipped.1));
        }
        if self.chapters {
            let start = self.media.info().start_time.unwrap_or(0.0);
            muxer.copy_chapters(&self.media, self.from - start, self.to - start);
        }
        if self.map.iter().all(Option::is_none) {
            self.ended = true;
        }
        Ok(())
    }

    /// Copies the packets up to `until` (seconds from the start of the video).
    fn write_until(&mut self, muxer: &mut Muxer, until: f64) -> Result<()> {
        let start = self.media.info().start_time.unwrap_or(0.0);
        let until = until + start;
        while !self.ended {
            let p = match self.next.take() {
                Some(p) => p,
                None => match self.media.read_packet()? {
                    Some(p) => p,
                    None => {
                        self.ended = true;
                        break;
                    }
                },
            };
            let Some(index) = self.map.get(p.stream).copied().flatten() else { continue };
            let t = p.pts.or(p.dts).unwrap_or(self.from);
            if t > until {
                self.next = Some(p);
                break;
            }
            if t >= self.to {
                // Subtitles and sound may run on a little; nothing past the end's wanted.
                continue;
            }
            if t + 1e-4 < self.from {
                continue;
            }
            muxer.write(index, &p, self.from)?;
        }
        Ok(())
    }
}

/// The GPU's half of encoding: each picture (in system memory, as the engine gives it)
/// back on the GPU, the display's sharpening and grain added, made YUV, and brought back.
struct Prep {
    stream: Stream,
    kernels: &'static Kernels,
    src: DeviceBuffer,
    src_pitch: usize,
    planes: DeviceBuffer,
    plane_pitch: usize,
    host: PinnedBuffer,
    width: u32,
    height: u32,
    ten_bit: bool,
}

impl Prep {
    fn new(width: u32, height: u32, row_bytes: usize, ten_bit: bool) -> Result<Self> {
        let cuda = Cuda::get()?;
        cuda.enter()?;
        let kernels = Kernels::get(cuda)?;
        let stream = Stream::new(cuda)?;
        let (src, src_pitch) = DeviceBuffer::rows(cuda, row_bytes, height as usize)?;
        // Luma, then chroma (half as many rows), at one pitch.
        let px = if ten_bit { 2 } else { 1 };
        let rows = height as usize + height.div_ceil(2) as usize;
        let (planes, plane_pitch) = DeviceBuffer::rows(cuda, width as usize * px, rows)?;
        let host = PinnedBuffer::new(cuda, plane_pitch * rows)?;
        Ok(Self { stream, kernels, src, src_pitch, planes, plane_pitch, host, width, height, ten_bit })
    }

    /// The luma and chroma planes, and their pitch.
    fn run(&mut self, pic: &[u8], pitch: usize, format: i32, look: Look, hdr: bool) -> Result<(&[u8], &[u8], usize)> {
        let (w, h) = (self.width, self.height);
        let row_bytes = w as usize * if format == 2 { 8 } else { 4 };
        anyhow::ensure!(pic.len() >= pitch * (h as usize - 1) + row_bytes, "the picture's smaller than its size");
        let luma = self.plane_pitch * h as usize;
        let out = Yuv420 {
            y: self.planes.ptr(),
            y_pitch: self.plane_pitch,
            uv: self.planes.ptr() + luma as u64,
            uv_pitch: self.plane_pitch,
            ten_bit: self.ten_bit,
        };
        let dither = !self.ten_bit && (format != 0 || look.sharpen > 0.0 || look.grain > 0.0);
        let px = if self.ten_bit { 2 } else { 1 };
        let rows = h as usize + h.div_ceil(2) as usize;
        // SAFETY: the buffers were made for these sizes; the picture's checked above; and
        // everything's waited for before it's read or the picture goes.
        unsafe {
            Copy2d {
                src: Mem::Host { ptr: pic.as_ptr().cast(), pitch },
                dst: self.src.mem(self.src_pitch),
                row_bytes,
                rows: h as usize,
            }
            .enqueue(&self.stream)?;
            self.kernels.rgb_to_yuv420(
                &self.stream,
                self.src.ptr(),
                self.src_pitch,
                w,
                h,
                format,
                look,
                hdr,
                dither,
                &out,
            )?;
            Copy2d {
                src: self.planes.mem(self.plane_pitch),
                dst: self.host.mem(self.plane_pitch),
                row_bytes: w as usize * px,
                rows,
            }
            .enqueue(&self.stream)?;
        }
        self.stream.sync()?;
        let (y, uv) = self.host.bytes().split_at(luma);
        Ok((y, uv, self.plane_pitch))
    }
}

/// `sharpsight export`: exports a file without a window, with the saved settings.
#[derive(clap::Args)]
pub struct ExportCli {
    file: PathBuf,
    /// The file to write (else one beside the others exported).
    out: Option<PathBuf>,
    /// h264, hevc or av1.
    #[arg(long)]
    codec: Option<String>,
    /// Constant quality (lower is better).
    #[arg(long, conflicts_with = "mbps")]
    cq: Option<u32>,
    #[arg(long)]
    mbps: Option<f32>,
    /// NVENC's preset, 1 to 7.
    #[arg(long)]
    preset: Option<u8>,
    /// 8 or 10.
    #[arg(long)]
    bits: Option<u8>,
    /// video, double, 1080, 1440 or 2160.
    #[arg(long)]
    size: Option<String>,
    /// video, double, 60 or 120.
    #[arg(long)]
    rate: Option<String>,
    #[arg(long)]
    from: Option<f64>,
    #[arg(long)]
    to: Option<f64>,
    #[arg(long)]
    mkv: bool,
    #[arg(long)]
    no_audio: bool,
    #[arg(long)]
    sdr: bool,
    /// Turn the enhancements off.
    #[arg(long)]
    off: bool,
}

pub fn cli(a: ExportCli) -> Result<()> {
    let settings = crate::settings::Settings::load();
    let mut s = settings.export.clone();
    if let Some(c) = &a.codec {
        s.codec = match c.as_str() {
            "h264" => Codec::H264,
            "hevc" => Codec::Hevc,
            "av1" => Codec::Av1,
            _ => bail!("--codec takes h264, hevc or av1"),
        };
    }
    if let Some(q) = a.cq {
        s.constant_quality = true;
        s.quality = q;
    }
    if let Some(m) = a.mbps {
        s.constant_quality = false;
        s.mbps = m;
    }
    if let Some(p) = a.preset {
        s.preset = p;
    }
    if let Some(b) = a.bits {
        s.ten_bit = b == 10;
    }
    if let Some(z) = &a.size {
        s.size = match z.as_str() {
            "video" => ExportSize::Video,
            "double" => ExportSize::Double,
            "1080" => ExportSize::P1080,
            "1440" => ExportSize::P1440,
            "2160" => ExportSize::P2160,
            _ => bail!("--size takes video, double, 1080, 1440 or 2160"),
        };
    }
    if let Some(r) = &a.rate {
        s.rate = match r.as_str() {
            "video" => ExportRate::Video,
            "double" => ExportRate::Double,
            "60" => ExportRate::Fps60,
            "120" => ExportRate::Fps120,
            _ => bail!("--rate takes video, double, 60 or 120"),
        };
    }
    if a.mkv {
        s.container = Container::Mkv;
    }
    if a.no_audio {
        s.audio = false;
    }
    if a.sdr {
        s.keep_hdr = false;
    }
    let mut enhance = settings.enhance.clone();
    if a.off {
        enhance.enabled = false;
    }
    let trimmed = a.from.is_some() || a.to.is_some();
    let output = a.out.clone().unwrap_or_else(|| output_for(&a.file, &s.folder(), s.container, trimmed, |_| false));
    let job = Job {
        input: a.file.clone(),
        output: output.clone(),
        settings: s,
        enhance,
        deinterlace: settings.deinterlace,
        region: None,
        from: a.from,
        to: a.to,
    };
    let running = Running::start(job, || {});
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_millis(200));
        let p = running.progress();
        if p.state.over() {
            match p.state {
                State::Done => {
                    println!(
                        "done: {} frames in {:.1} s ({:.1} fps), {:.1} MB, to {}",
                        p.frames,
                        p.elapsed,
                        p.frames as f64 / p.elapsed.max(0.001),
                        p.bytes as f64 / 1e6,
                        output.display()
                    );
                    for n in &p.notes {
                        println!("note: {n}");
                    }
                    return Ok(());
                }
                State::Failed(e) => bail!("{e}"),
                _ => bail!("cancelled"),
            }
        }
        if last.elapsed() > Duration::from_secs(1) {
            last = Instant::now();
            println!(
                "{:?} {:5.1}% {:6} frames {:6.1} fps {:7.1} MB eta {}",
                p.state,
                p.fraction() * 100.0,
                p.frames,
                p.fps,
                p.bytes as f64 / 1e6,
                p.eta().map_or("-".into(), clock)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_rates_as_fractions() {
        assert_eq!(rational(23.976), (24000, 1001));
        assert_eq!(rational(24000.0 / 1001.0), (24000, 1001));
        assert_eq!(rational(59.94), (60000, 1001));
        assert_eq!(rational(60.0), (60, 1));
        assert_eq!(rational(25.0), (25, 1));
        assert_eq!(rational(12.5), (12500, 1000));
    }

    #[test]
    fn sizes_fit_the_shape() {
        assert_eq!(target_size(ExportSize::P2160, 1080, 16.0 / 9.0, 0), (3840, 2160));
        assert_eq!(target_size(ExportSize::Video, 1080, 16.0 / 9.0, 0), (1920, 1080));
        assert_eq!(target_size(ExportSize::Double, 480, 4.0 / 3.0, 0), (1280, 960));
        // A phone's portrait video, stored on its side: 1080p upright is 1080 tall.
        assert_eq!(target_size(ExportSize::P1080, 1080, 16.0 / 9.0, 1), (1080, 608));
    }

    #[test]
    fn names_dont_overwrite() {
        let dir = std::env::temp_dir().join(format!("ss-export-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let a = output_for(Path::new("x/clip.mkv"), &dir, Container::Mp4, false, |_| false);
        std::fs::write(&a, b"").unwrap();
        let b = output_for(Path::new("x/clip.mkv"), &dir, Container::Mp4, false, |_| false);
        assert_ne!(a, b);
        let c = output_for(Path::new("x/clip.mkv"), &dir, Container::Mp4, false, |p| p == b);
        assert!(c != a && c != b);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn failed_and_cancelled_jobs_go_round_again() {
        let dir = std::env::temp_dir().join(format!("ss-export-retry-{}", std::process::id()));
        let job = Job {
            input: PathBuf::from("x/clip.mkv"),
            output: dir.join("clip.mp4"),
            settings: ExportSettings::default(),
            enhance: Enhance::default(),
            deinterlace: Deinterlace::default(),
            region: None,
            from: None,
            to: None,
        };
        let mut q = Queue::default();
        q.push(job.clone());
        q.push(job);
        q.jobs[0].2.state = State::Failed("no".into());
        q.jobs[1].2.state = State::Done;
        q.retry(1);
        assert_eq!(q.jobs[1].2.state, State::Done, "done stays done");
        q.retry(0);
        assert_eq!(q.jobs[0].2.state, State::Waiting);
        assert_ne!(q.jobs[0].0.output, q.jobs[1].0.output);
    }
}
