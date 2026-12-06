//! The SDK's effects: Video Super Resolution (`VideoSuperRes`, whose modes include
//! denoise and deblur) and RTX HDR (`TrueHDR`).

use std::ffi::{CStr, CString};
use std::sync::Arc;

use anyhow::{Result, bail};

use crate::ffi::{self, Handle};
use crate::{Image, Sdk, Stream, check};

/// One of the SDK's effects, with the CUDA stream it runs on (shared with the rest of the
/// frame's work, so it runs in order with it).
pub struct Effect {
    sdk: &'static Sdk,
    handle: Handle,
    stream: Arc<Stream>,
    selector: &'static str,
    /// What it was loaded for (see [`load_for`](Self::load_for)), so it can be used again.
    loaded: Option<Vec<u64>>,
}

// SAFETY: an effect is used by one thread at a time (it's `!Sync`), on any thread.
unsafe impl Send for Effect {}

impl Effect {
    pub fn new(sdk: &'static Sdk, selector: &'static str, stream: Arc<Stream>) -> Result<Self> {
        sdk.enter()?;
        let name = CString::new(selector)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: an out-parameter.
        check(&sdk.fns, unsafe { (sdk.fns.create_effect)(name.as_ptr(), &mut handle) }, selector)?;
        let mut effect = Self { sdk, handle, stream, selector, loaded: None };
        effect.set_stream()?;
        Ok(effect)
    }

    /// One loaded before for `shape` on `stream` (by [`load_for`](Self::load_for)), since
    /// dropped: it needs its images set (and anything else that may differ), but not
    /// loading. Loading is what costs: the SDK doesn't give back what a load takes, even
    /// when the effect's destroyed (about 400 MB for VSR at 1440p, as of SDK 1.3), so
    /// loading one per video or window size ran the GPU out of memory after a few. (Only
    /// on the same stream: a loaded effect moved to another won't run.)
    pub fn used(sdk: &'static Sdk, selector: &'static str, shape: &[u64], stream: &Arc<Stream>) -> Option<Self> {
        sdk.enter().ok()?;
        let mut spare = SPARE.lock().unwrap_or_else(|p| p.into_inner());
        let i = spare
            .iter()
            .position(|s| s.selector == selector && *s.shape == *shape && Arc::ptr_eq(&s.stream, stream))?;
        let s = spare.swap_remove(i);
        Some(Self { sdk, handle: s.handle, stream: s.stream, selector, loaded: Some(s.shape) })
    }

    fn set_stream(&mut self) -> Result<()> {
        // SAFETY: our effect, and a stream it keeps.
        let status = unsafe { (self.sdk.fns.set_cuda_stream)(self.handle, c"CudaStream".as_ptr(), self.stream.raw()) };
        check(&self.sdk.fns, status, "setting the CUDA stream")
    }

    pub fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    fn param(name: &str) -> CString {
        CString::new(name).expect("a parameter name without NULs")
    }

    pub fn set_u32(&mut self, name: &str, value: u32) -> Result<()> {
        let p = Self::param(name);
        // SAFETY: our effect.
        let status = unsafe { (self.sdk.fns.set_u32)(self.handle, p.as_ptr(), value) };
        check(&self.sdk.fns, status, &format!("setting {}'s {name} to {value}", self.selector))
    }

    pub fn set_f32(&mut self, name: &str, value: f32) -> Result<()> {
        let p = Self::param(name);
        // SAFETY: our effect.
        let status = unsafe { (self.sdk.fns.set_f32)(self.handle, p.as_ptr(), value) };
        check(&self.sdk.fns, status, &format!("setting {}'s {name} to {value}", self.selector))
    }

    /// `image` must outlive its use by the effect (it's referenced, not copied).
    pub fn set_image(&mut self, name: &str, image: &mut Image) -> Result<()> {
        let p = Self::param(name);
        // SAFETY: our effect and a valid image, which the caller keeps.
        let status = unsafe { (self.sdk.fns.set_image)(self.handle, p.as_ptr(), &mut *image.raw) };
        check(&self.sdk.fns, status, &format!("giving {} its {name}", self.selector))
    }

    /// What the effect says about itself (its "Info"), if anything.
    pub fn info(&self) -> Option<String> {
        let mut s = std::ptr::null();
        // SAFETY: our effect; an out-parameter.
        let status = unsafe { (self.sdk.fns.get_string)(self.handle, c"Info".as_ptr(), &mut s) };
        // SAFETY: a NUL-terminated string the effect owns.
        (status == ffi::SUCCESS && !s.is_null()).then(|| unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
    }

    pub fn load(&mut self) -> Result<()> {
        // SAFETY: our effect.
        check(&self.sdk.fns, unsafe { (self.sdk.fns.load)(self.handle) }, &format!("loading {}", self.selector))
    }

    /// [`load`](Self::load)s it, for `shape` (everything about its images and settings
    /// that loading depends on): when dropped, it's kept to be [`used`](Self::used) again
    /// for the same.
    pub fn load_for(&mut self, shape: Vec<u64>) -> Result<()> {
        self.loaded = None;
        self.load()?;
        let loads = LOADS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let free = self.sdk.cuda.memory_info().map_or(0, |(f, _)| f >> 20);
        log::info!("loaded {} ({loads} loaded this run; {free} MB of GPU memory free)", self.selector);
        self.loaded = Some(shape);
        Ok(())
    }

    /// Runs it on its stream, without waiting for it to finish.
    pub fn run(&mut self) -> Result<()> {
        // SAFETY: our effect, loaded, with its images set.
        check(&self.sdk.fns, unsafe { (self.sdk.fns.run)(self.handle, 1) }, &format!("running {}", self.selector))
    }

    /// Waits for everything queued on its stream.
    pub fn wait(&self) -> Result<()> {
        self.stream.sync()
    }
}

impl Drop for Effect {
    fn drop(&mut self) {
        // The stream is finished with first: queued runs may still be using the effect.
        let done = self.stream.sync().is_ok();
        match self.loaded.take() {
            Some(shape) if done => {
                SPARE.lock().unwrap_or_else(|p| p.into_inner()).push(Spare {
                    selector: self.selector,
                    shape,
                    handle: self.handle,
                    stream: self.stream.clone(),
                });
            }
            // Never loaded (nothing to keep), or the GPU's in trouble.
            // SAFETY: ours, no longer used.
            _ => unsafe {
                (self.sdk.fns.destroy_effect)(self.handle);
            },
        }
    }
}

/// A loaded effect no one's using, kept for its load.
struct Spare {
    selector: &'static str,
    shape: Vec<u64>,
    handle: Handle,
    /// The one it was loaded on.
    stream: Arc<Stream>,
}

// SAFETY: a handle no thread is using (and a stream, which is Send); whichever takes it
// uses it alone.
unsafe impl Send for Spare {}

/// Effects done with, to be used again (destroying them would give nothing back).
static SPARE: std::sync::Mutex<Vec<Spare>> = std::sync::Mutex::new(Vec::new());

/// Effects loaded, this run.
static LOADS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// What Video Super Resolution does to a frame: its `QualityLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Plain bicubic scaling (no AI), to compare against.
    Bicubic,
    /// Upscaling, for most video (it also cleans up compression).
    Standard(Level),
    /// Upscaling for clean sources (lossless, high bitrate), keeping fine detail.
    HighBitrate(Level),
    /// Upscaling for heavily compressed streams (Ampere and newer only). Medium or Ultra.
    Streaming(Level),
    /// Noise removal, at the same size.
    Denoise(Level),
    /// Sharpening, at the same size.
    Deblur(Level),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum Level {
    Low,
    Medium,
    High,
    Ultra,
}

impl Level {
    pub const ALL: [Level; 4] = [Level::Low, Level::Medium, Level::High, Level::Ultra];

    fn offset(self) -> u32 {
        self as u32
    }
}

impl Mode {
    /// The SDK's number for it (`QualityLevel`).
    pub fn quality_level(self) -> u32 {
        match self {
            Mode::Bicubic => 0,
            Mode::Standard(l) => 1 + l.offset(),
            Mode::Denoise(l) => 8 + l.offset(),
            Mode::Deblur(l) => 12 + l.offset(),
            Mode::HighBitrate(l) => 16 + l.offset(),
            // Only 21 and 23 exist; Low and High round to the nearest.
            Mode::Streaming(l) => {
                if l <= Level::Medium {
                    21
                } else {
                    23
                }
            }
        }
    }

    /// Whether it changes the size (denoise and deblur don't).
    pub fn scales(self) -> bool {
        !matches!(self, Mode::Denoise(_) | Mode::Deblur(_))
    }

    pub fn level(self) -> Option<Level> {
        match self {
            Mode::Bicubic => None,
            Mode::Standard(l) | Mode::HighBitrate(l) | Mode::Streaming(l) | Mode::Denoise(l) | Mode::Deblur(l) => {
                Some(l)
            }
        }
    }
}

/// Video Super Resolution from RGBA in CUDA memory to RGBA in CUDA memory, with its mode,
/// strength and output size changeable between frames.
pub struct SuperRes {
    effect: Effect,
    input: Image,
    output: Image,
    mode: Mode,
    strength: f32,
}

impl SuperRes {
    /// From `input` frames into `output` (which it keeps), sized as each is, on `stream`.
    pub fn new(
        sdk: &'static Sdk,
        input: Image,
        output: Image,
        mode: Mode,
        strength: f32,
        stream: Arc<Stream>,
    ) -> Result<Self> {
        if !mode.scales() && (input.width(), input.height()) != (output.width(), output.height()) {
            bail!("{mode:?} keeps the size: its output has to be {}x{}", input.width(), input.height());
        }
        if input.is_rgb10a2() != output.is_rgb10a2() {
            bail!("VSR's input and output are both 8-bit or both 10-bit");
        }
        keep_ngx_running(sdk);
        // Same-size modes and upscaling are different models.
        let shape: Vec<u64> =
            [input.shape(), output.shape()].concat().into_iter().chain([u64::from(mode.scales())]).collect();
        let (effect, used) = match Effect::used(sdk, "VideoSuperRes", &shape, &stream) {
            Some(e) => (e, true),
            None => (Effect::new(sdk, "VideoSuperRes", stream)?, false),
        };
        let mut sr = Self { effect, input, output, mode, strength };
        if !used {
            // 0: RGBA8 in and out; 1: RGB10A2 in and out. Only before loading (setting it
            // again undoes the load); the shape has the images' pixels, so it's the same.
            sr.effect.set_u32("ImageEncodingMode", u32::from(sr.input.is_rgb10a2()))?;
        }
        sr.effect.set_image("SrcImage0", &mut sr.input)?;
        sr.effect.set_image("DstImage0", &mut sr.output)?;
        sr.effect.set_u32("QualityLevel", mode.quality_level())?;
        sr.effect.set_f32("Strength", strength)?;
        if !used {
            sr.effect.load_for(shape)?;
            if let Some(info) = sr.effect.info() {
                log::debug!("VideoSuperRes: {info}");
            }
        }
        Ok(sr)
    }

    /// Where each frame goes before [`run`](Self::run).
    pub fn input(&mut self) -> &mut Image {
        &mut self.input
    }

    pub fn output(&self) -> &Image {
        &self.output
    }

    pub fn stream(&self) -> &Arc<Stream> {
        self.effect.stream()
    }

    pub fn strength(&self) -> f32 {
        self.strength
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: Mode) -> Result<()> {
        if mode == self.mode {
            return Ok(());
        }
        if mode.scales() != self.mode.scales() {
            bail!("switching between scaling and same-size modes needs a new output");
        }
        self.effect.set_u32("QualityLevel", mode.quality_level())?;
        self.mode = mode;
        Ok(())
    }

    pub fn set_strength(&mut self, strength: f32) -> Result<()> {
        let strength = strength.clamp(0.0, 1.0);
        if strength != self.strength {
            self.effect.set_f32("Strength", strength)?;
            self.strength = strength;
        }
        Ok(())
    }

    /// Queues the effect on the input; [`wait`](Self::wait) for it to finish.
    pub fn run(&mut self) -> Result<()> {
        self.effect.run()
    }

    pub fn wait(&self) -> Result<()> {
        self.effect.wait()
    }
}

/// Keeps a small effect loaded for the rest of the run. NVIDIA's runtime (NGX) shuts down
/// when its last effect is destroyed, and that shutdown can stall indefinitely (in its
/// telemetry), so it's never allowed to happen: not when an effect is replaced (a new
/// size), nor at exit (statics aren't dropped).
fn keep_ngx_running(sdk: &'static Sdk) {
    static KEEPER: std::sync::OnceLock<std::sync::Mutex<Option<Effect>>> = std::sync::OnceLock::new();
    KEEPER.get_or_init(|| {
        let keeper = (|| -> Result<Effect> {
            let mut input = Image::rgba(sdk, 640, 360)?;
            let mut output = Image::rgba(sdk, 1280, 720)?;
            let mut e = Effect::new(sdk, "VideoSuperRes", Arc::new(Stream::new(sdk.cuda)?))?;
            e.set_image("SrcImage0", &mut input)?;
            e.set_image("DstImage0", &mut output)?;
            e.set_u32("QualityLevel", Mode::Bicubic.quality_level())?;
            e.load()?;
            // Its images are never used again, but must outlive it: leaked with it.
            std::mem::forget(input);
            std::mem::forget(output);
            Ok(e)
        })();
        std::sync::Mutex::new(keeper.inspect_err(|e| log::debug!("no keeper effect: {e:#}")).ok())
    });
}

/// RTX HDR's tuning ("tunables"), as NVIDIA's App shows them. Defaults are the SDK's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrueHdrTuning {
    /// 0–200, 100 neutral.
    pub contrast: u32,
    /// 0–200, 100 neutral.
    pub saturation: u32,
    /// Mid-grey brightness, 10–100.
    pub middle_gray: u32,
    /// Peak brightness, in nits, 400–2000.
    pub peak_nits: u32,
    pub debanding: bool,
}

impl Default for TrueHdrTuning {
    fn default() -> Self {
        Self { contrast: 100, saturation: 100, middle_gray: 50, peak_nits: 650, debanding: true }
    }
}

/// RTX HDR: SDR RGBA8 in, HDR10 (PQ, BT.2020) [`Pixels::Rgb10A2`](crate::Pixels::Rgb10A2) out,
/// at the same size.
pub struct TrueHdr {
    effect: Effect,
    input: Image,
    output: Image,
    tuning: TrueHdrTuning,
}

impl TrueHdr {
    pub fn new(
        sdk: &'static Sdk,
        input: Image,
        output: Image,
        tuning: TrueHdrTuning,
        stream: Arc<Stream>,
    ) -> Result<Self> {
        keep_ngx_running(sdk);
        let shape = [input.shape(), output.shape()].concat();
        let (effect, used) = match Effect::used(sdk, "TrueHDR", &shape, &stream) {
            Some(e) => (e, true),
            None => (Effect::new(sdk, "TrueHDR", stream)?, false),
        };
        let mut t = Self { effect, input, output, tuning };
        t.effect.set_image("SrcImage0", &mut t.input)?;
        t.effect.set_image("DstImage0", &mut t.output)?;
        t.apply(tuning, true)?;
        if !used {
            t.effect.load_for(shape)?;
        }
        Ok(t)
    }

    pub fn input(&mut self) -> &mut Image {
        &mut self.input
    }

    pub fn output(&self) -> &Image {
        &self.output
    }

    pub fn tuning(&self) -> TrueHdrTuning {
        self.tuning
    }

    pub fn set_tuning(&mut self, tuning: TrueHdrTuning) -> Result<()> {
        self.apply(tuning, false)
    }

    fn apply(&mut self, t: TrueHdrTuning, all: bool) -> Result<()> {
        let old = self.tuning;
        let set =
            |e: &mut Effect, name, new: u32, old: u32| if all || new != old { e.set_u32(name, new) } else { Ok(()) };
        set(&mut self.effect, "Contrast", t.contrast.min(200), old.contrast)?;
        set(&mut self.effect, "Saturation", t.saturation.min(200), old.saturation)?;
        set(&mut self.effect, "MiddleGray", t.middle_gray.clamp(10, 100), old.middle_gray)?;
        set(&mut self.effect, "Luminance", t.peak_nits.clamp(400, 2000), old.peak_nits)?;
        set(&mut self.effect, "DebandingOff", u32::from(!t.debanding), u32::from(!old.debanding))?;
        self.tuning = t;
        Ok(())
    }

    pub fn run(&mut self) -> Result<()> {
        self.effect.run()
    }

    pub fn wait(&self) -> Result<()> {
        self.effect.wait()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_are_the_sdks_numbers() {
        assert_eq!(Mode::Bicubic.quality_level(), 0);
        assert_eq!(Mode::Standard(Level::Ultra).quality_level(), 4);
        assert_eq!(Mode::Denoise(Level::Low).quality_level(), 8);
        assert_eq!(Mode::Deblur(Level::Ultra).quality_level(), 15);
        assert_eq!(Mode::HighBitrate(Level::Medium).quality_level(), 17);
        assert_eq!(Mode::Streaming(Level::Low).quality_level(), 21);
        assert_eq!(Mode::Streaming(Level::High).quality_level(), 23);
        assert!(!Mode::Deblur(Level::Low).scales());
    }
}

/// How hard Video Frame Generation works at its in-between frames: its `Mode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum FrameGenQuality {
    Low,
    Medium,
    High,
}

impl FrameGenQuality {
    pub const ALL: [FrameGenQuality; 3] = [FrameGenQuality::Low, FrameGenQuality::Medium, FrameGenQuality::High];

    /// From "low", "medium" or "high".
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|q| q.name().eq_ignore_ascii_case(s))
    }

    pub fn name(self) -> &'static str {
        match self {
            FrameGenQuality::Low => "Low",
            FrameGenQuality::Medium => "Medium",
            FrameGenQuality::High => "High",
        }
    }
}

/// Video Frame Generation: a frame in between two others, all RGBA8 or all RGB10A2, one
/// size, in CUDA memory.
pub struct FrameGen {
    effect: Effect,
    previous: Image,
    current: Image,
    output: Image,
    quality: FrameGenQuality,
}

impl FrameGen {
    /// Makes in-betweens of the frames in `previous` (t = 0) and `current` (t = 1) into
    /// `output`, which it keeps.
    pub fn new(
        sdk: &'static Sdk,
        previous: Image,
        current: Image,
        output: Image,
        quality: FrameGenQuality,
        stream: Arc<Stream>,
    ) -> Result<Self> {
        let size = |i: &Image| (i.width(), i.height(), i.is_rgb10a2());
        if size(&previous) != size(&output) || size(&current) != size(&output) {
            bail!("frame generation's frames are all one size and format");
        }
        keep_ngx_running(sdk);
        let shape: Vec<u64> =
            [previous.shape(), current.shape(), output.shape()].concat().into_iter().chain([quality as u64]).collect();
        let (effect, used) = match Effect::used(sdk, "VideoFrameGeneration", &shape, &stream) {
            Some(e) => (e, true),
            None => (Effect::new(sdk, "VideoFrameGeneration", stream)?, false),
        };
        let mut f = Self { effect, previous, current, output, quality };
        f.effect.set_u32("InputWidth", f.output.width())?;
        f.effect.set_u32("InputHeight", f.output.height())?;
        f.effect.set_u32("Mode", quality as u32)?;
        f.effect.set_image("SrcImage0", &mut f.previous)?;
        f.effect.set_image("SrcImage1", &mut f.current)?;
        f.effect.set_image("DstImage0", &mut f.output)?;
        if !used {
            f.effect.load_for(shape)?;
            if let Some(info) = f.effect.info() {
                log::debug!("VideoFrameGeneration: {info}");
            }
        }
        Ok(f)
    }

    pub fn quality(&self) -> FrameGenQuality {
        self.quality
    }

    /// Queues the frame at `t` (between 0 and 1) into the output.
    pub fn run_at(&mut self, t: f32) -> Result<()> {
        self.effect.set_u32("FrameMultiplier", 0)?;
        self.effect.set_f32("Timestep", t.clamp(0.001, 0.999))?;
        self.effect.run()
    }
}
