//! What the user has chosen, kept between runs (settings.toml in the config folder):
//! the enhancement panel's settings, named presets of them, and player preferences.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sharpsight_vfx::{Level, Mode, TrueHdrTuning};

use crate::tracks::{FolderChoice, SubMode};

/// Everything the enhancement panel sets: what's done to each frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Enhance {
    /// Off shows the video as decoded, scaled by the display shader alone.
    pub enabled: bool,
    pub upscale: Upscale,
    /// A same-size pass before upscaling.
    pub restore: Restore,
    pub output: OutputSize,
    pub hdr: Hdr,
    /// Contrast-adaptive sharpening as it's drawn, 0 (none) to 1.
    pub sharpen: f32,
    /// Subsampled colour (4:2:0 and 4:2:2) sharpened along luma's edges as it's upsampled.
    pub chroma_from_luma: bool,
    /// Smoothing of banding in gradients, 0 (off) to 1.
    pub deband: f32,
    /// Skin texture put back (by a small trained network, before upscaling), 0 (off) to 1.
    pub skin: f32,
    /// Noise and grain taken off (by a trained network, from this frame and the two
    /// before, before anything else), 0 (off) to 1.
    pub denoise: f32,
    /// A long shutter's motion blur taken back off (by a trained network, from this frame
    /// and the two before, before upscaling), 0 (off) to 1.
    pub motion_deblur: f32,
    /// Film grain added as it's drawn, after upscaling, 0 (none) to 1.
    pub grain: f32,
    /// Shaky video steadied (the picture cropped a little and moved against the shake), 0
    /// (off) to 1 (the most cropped, for the worst shake).
    pub steady: f32,
    /// Frames made in between the video's, up to the display's refresh rate.
    pub frame_gen: FrameGen,
    /// The best VSR level (and frame generation quality) the GPU keeps up with, chosen as
    /// it plays, in place of the ones set.
    pub auto: bool,
}

/// Video Frame Generation: in-between frames, up to a rate (the display's, say: 60 fps on a
/// 120 Hz display gets one between each two; 24 on 144 Hz, five; 24 on 60 Hz, a picture
/// every refresh, most of them made).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameGen {
    pub enabled: bool,
    pub quality: sharpsight_vfx::FrameGenQuality,
    pub target: FrameGenTarget,
    /// Sharpsight's own (the GPU's optical flow hardware's motion, then a kernel that moves
    /// and blends the frames) rather than NVIDIA's: without NVIDIA's SDK, and for 16-bit
    /// float frames too.
    pub ours: bool,
}

/// How many pictures a second frame generation makes the video up to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FrameGenTarget {
    /// The display's refresh rate.
    #[default]
    Display,
    Fps60,
    Fps120,
    /// Twice the video's frame rate.
    Double,
}

impl FrameGenTarget {
    pub const ALL: [FrameGenTarget; 4] =
        [FrameGenTarget::Display, FrameGenTarget::Fps60, FrameGenTarget::Fps120, FrameGenTarget::Double];

    pub fn label(self) -> &'static str {
        match self {
            FrameGenTarget::Display => "Up to the display's rate",
            FrameGenTarget::Fps60 => "Up to 60 fps",
            FrameGenTarget::Fps120 => "Up to 120 fps",
            FrameGenTarget::Double => "Twice the video's",
        }
    }
}

impl Default for FrameGen {
    fn default() -> Self {
        Self {
            enabled: false,
            quality: sharpsight_vfx::FrameGenQuality::Medium,
            target: FrameGenTarget::Display,
            ours: false,
        }
    }
}

impl FrameGen {
    /// Pictures a second to show, in the video's time, for video of `fps` on a display of
    /// `hz` (refreshes a second, over the playing `speed`), making no more than `most`
    /// for each of the video's frames; None when there's nothing to make. Never more than
    /// the display shows.
    pub fn rate(&self, fps: f64, hz: f64, speed: f64, most: u32) -> Option<f64> {
        if !self.enabled || fps <= 0.0 || hz <= 0.0 {
            return None;
        }
        let speed = speed.max(0.01);
        let want = match self.target {
            FrameGenTarget::Display => hz,
            FrameGenTarget::Fps60 => 60.0 / speed,
            FrameGenTarget::Fps120 => 120.0 / speed,
            FrameGenTarget::Double => fps * 2.0,
        };
        let want = want.min(hz);
        // More than the slots kept allow (very slow motion): a rate that goes into the one
        // wanted a whole number of times, so each picture's up as many refreshes as the next
        // (at 0.1x on 60 Hz, 600 a second of the video's time, with 275 allowed: 200, three
        // refreshes each, not 275's two and three by turns).
        let most = fps * most.max(1) as f64;
        let r = if want > most * 1.001 { want / (want / most).ceil() } else { want };
        (r > fps * 1.05).then_some(r)
    }

    /// Pictures shown for each of the video's frames, at most (1: none made).
    pub fn multiplier(&self, fps: f64, hz: f64, speed: f64, most: u32) -> u32 {
        self.rate(fps, hz, speed, most).map_or(1, |r| (r / fps - 0.01).ceil().max(1.0) as u32)
    }
}

/// Whether showing `rate` pictures a second of `fps` video is a whole number for each frame
/// (spread evenly between each two), or not (put on an even grid of its own).
pub fn whole_multiple(rate: f64, fps: f64) -> bool {
    let k = rate / fps;
    (k - k.round()).abs() < 0.01
}

impl Default for Enhance {
    fn default() -> Self {
        Self {
            enabled: true,
            upscale: Upscale::default(),
            restore: Restore::default(),
            output: OutputSize::Fit,
            hdr: Hdr::default(),
            sharpen: 0.0,
            chroma_from_luma: true,
            deband: 0.0,
            skin: 0.0,
            denoise: 0.0,
            motion_deblur: 0.0,
            grain: 0.0,
            steady: 0.0,
            frame_gen: FrameGen::default(),
            auto: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    /// Chosen for each video from its bitrate (see [`Family::guess`]).
    Auto,
    /// VSR's default: upscaling that also cleans up compression.
    Standard,
    /// For clean sources (Blu-ray remuxes, lossless): keeps fine detail and grain.
    HighBitrate,
    /// For heavily compressed streams and old web video.
    Streaming,
    /// Plain bicubic (no AI), to compare against.
    Bicubic,
    /// Sharpsight's own upscaler, in place of VSR: what the engine is given when the
    /// upscaler is Sharpsight (`Upscale::for_engine`), and how earlier versions saved that
    /// choice (`Upscale::settle`). Not a source type: never offered as one.
    Sharpsight,
}

/// Whose upscaler makes the picture bigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Upscaler {
    /// Sharpsight's own: to twice the size, with detail that stays steady from frame to
    /// frame; Ultra scores level with VSR's best for about the same GPU time
    /// (docs/research.md). HDR goes to it as PQ.
    #[default]
    Sharpsight,
    /// NVIDIA's RTX Video Super Resolution, with its source types and levels.
    Vsr,
}

impl Family {
    pub const ALL: [Family; 5] =
        [Family::Auto, Family::Standard, Family::HighBitrate, Family::Streaming, Family::Bicubic];

    pub fn label(self) -> &'static str {
        match self {
            Family::Auto => "Auto",
            Family::Standard => "Standard",
            Family::HighBitrate => "High bitrate",
            Family::Streaming => "Streaming",
            Family::Bicubic => "Bicubic (no AI)",
            Family::Sharpsight => "Sharpsight",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Family::Auto => {
                "Chosen for each video from how much data it has for its size, frame rate and codec: \
                 High bitrate for clean sources, Standard for the rest. (Streaming sharpens hard; on test \
                 video it scored below Standard at every bitrate, so Auto leaves it to you.)"
            }
            Family::Standard => "VSR's default: upscales and cleans up compression artefacts.",
            Family::HighBitrate => "For clean sources (Blu-ray, high-bitrate files): keeps fine detail and film grain.",
            Family::Streaming => {
                "For heavily compressed video (low-bitrate streams, old web video): removes blocking more \
                 aggressively."
            }
            Family::Bicubic => "Plain bicubic scaling, with no AI: to compare against.",
            Family::Sharpsight => {
                "Sharpsight's own upscaler, in place of VSR: to twice the video's size (the display \
                 scales the rest), with detail that stays steady from frame to frame. \
                 RTX Video's clean-up still runs first if it's on. Ultra (a network that works at the \
                 video's own size, not half) gets more detail back for more GPU time. Strength sets how \
                 much it adds to plain bicubic."
            }
        }
    }

    /// The levels that differ, lowest first, each with the level it's kept as and its name.
    /// Streaming has only two: Low and Medium run the same, as do High and Ultra.
    pub fn levels(self) -> &'static [(Level, &'static str)] {
        match self {
            Family::Streaming => &[(Level::Medium, "Low/Medium"), (Level::Ultra, "High/Ultra")],
            // Ultra: a network working at the video's own size, not half (1.6 ms a frame at
            // 960x400 on an RTX 5070 Ti, against 1.1).
            Family::Sharpsight => &[(Level::High, "Normal"), (Level::Ultra, "Ultra")],
            _ => &[(Level::Low, "Low"), (Level::Medium, "Medium"), (Level::High, "High"), (Level::Ultra, "Ultra")],
        }
    }

    /// The source type for a video, and why: from its bits per pixel per frame, made
    /// comparable across codecs by how much more each packs in than H.264.
    /// For example, 1080p24 H.264 at 30 Mb/s (a Blu-ray) is 0.6; a 5 Mb/s stream of the same
    /// is 0.1; 1080p30 AV1 at 2 Mb/s is 0.03 by bits, 0.06 as H.264 would need.
    /// Streaming isn't guessed: on test video it scored below Standard at every bitrate
    /// tried, down to 0.04 bits a pixel (docs/research.md).
    pub fn guess(codec: &str, bits_per_pixel: Option<f64>) -> (Family, String) {
        // Mastering, intra-only and lossless codecs: clean, whatever the rate.
        const CLEAN: [&str; 14] = [
            "prores", "dnxhd", "dnxhr", "ffv1", "rawvideo", "huffyuv", "ffvhuff", "utvideo", "v210", "v410", "cfhd",
            "magicyuv", "r210", "jpeg2000",
        ];
        if CLEAN.contains(&codec) {
            return (Family::HighBitrate, format!("{codec} is a mastering codec"));
        }
        let Some(bpp) = bits_per_pixel.filter(|b| b.is_finite() && *b > 0.0) else {
            return (Family::Standard, "the file doesn't say its bitrate".into());
        };
        // How many times H.264's efficiency each has, roughly (AV1's and HEVC's as measured:
        // where HighBitrate starts to beat Standard, against H.264's).
        let k = match codec {
            "av1" => 1.9,
            "hevc" | "vvc" => 1.4,
            "vp9" => 1.5,
            "h264" => 1.0,
            "vc1" | "wmv3" | "vp8" => 0.8,
            "mpeg4" | "msmpeg4v3" | "msmpeg4v2" => 0.7,
            "mpeg2video" => 0.5,
            "mpeg1video" | "h263" | "mjpeg" => 0.4,
            _ => 1.0,
        };
        let h264 = bpp * k;
        let family = if h264 >= HIGH_BITRATE_FROM { Family::HighBitrate } else { Family::Standard };
        (family, format!("{h264:.2} bits a pixel, as H.264 would need"))
    }

    /// Which of `levels` a level runs as.
    pub fn step(self, level: Level) -> usize {
        let levels = self.levels();
        levels.iter().position(|&(l, _)| level <= l).unwrap_or(levels.len() - 1)
    }

    pub fn level_name(self, level: Level) -> &'static str {
        self.levels()[self.step(level)].1
    }
}

/// Bits per pixel per frame, as H.264, from which video counts as clean (a Blu-ray is about
/// 0.6; a 10 Mb/s web copy 0.2): where HighBitrate's upscale starts to score above
/// Standard's, measured over a ladder of bitrates in three codecs (docs/research.md).
const HIGH_BITRATE_FROM: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Upscale {
    pub upscaler: Upscaler,
    /// VSR's source type and level.
    pub family: Family,
    pub level: Level,
    /// Sharpsight's upscaler's level: High (shown as Normal) or Ultra.
    pub ours_level: Level,
    /// How strongly VSR's enhancement is applied, 0 to 1.
    pub strength: f32,
    /// How much of the detail VSR smoothed away is put back, 0 (none) to 1 (all of it).
    pub recover: f32,
    /// Sharpsight's own upscaler mixed into VSR's when above 0, always as `BLEND` (it was a
    /// slider, so it's kept as a number: saved files still read). VSR then makes exactly
    /// twice the video's size, as ours does.
    pub blend: f32,
    /// Sharpsight's upscaler also when the video's shown no bigger than it is (in a window,
    /// or 4K on a 4K screen): twice the size, then scaled down to fit, as full screen does
    /// for smaller video. Auto does it for video up to 1080p (either way up), while the GPU
    /// keeps up: shown below its size with VSR's clean-up alone, compression blocks still
    /// showed (docs/research.md). Saved as true or false by earlier versions.
    pub ours_supersample: Supersample,
    /// With Sharpsight's upscaler, the VSR mode (the source type and level set for VSR)
    /// that cleans the video up at its own size when ours isn't making it bigger, as VSR
    /// does when it's the upscaler. Set by `for_engine`; not saved.
    #[serde(skip)]
    pub own_size: Option<Mode>,
}

/// When Sharpsight's upscaler supersamples (see `Upscale::ours_supersample`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(from = "SupersampleSaved")]
pub enum Supersample {
    #[default]
    Auto,
    On,
    Off,
}

impl Supersample {
    pub const ALL: [Supersample; 3] = [Supersample::Auto, Supersample::On, Supersample::Off];

    pub fn label(self) -> &'static str {
        match self {
            Supersample::Auto => "Auto",
            Supersample::On => "On",
            Supersample::Off => "Off",
        }
    }

    /// Whether to, for a `source` picture this size: Auto up to 1080p either way up
    /// (Windows only for now: Macs' GPUs haven't been measured with it).
    pub fn applies(self, source: (u32, u32)) -> bool {
        match self {
            Supersample::On => true,
            Supersample::Off => false,
            Supersample::Auto => {
                cfg!(not(target_os = "macos")) && source.0.min(source.1) <= 1080 && source.0.max(source.1) <= 1920
            }
        }
    }
}

/// As saved: a name, or (earlier versions) true for on and false, the default, for Auto.
#[derive(Deserialize)]
#[serde(untagged)]
enum SupersampleSaved {
    Was(bool),
    Name(String),
}

impl From<SupersampleSaved> for Supersample {
    fn from(s: SupersampleSaved) -> Self {
        match s {
            SupersampleSaved::Was(true) => Supersample::On,
            SupersampleSaved::Was(false) => Supersample::Auto,
            SupersampleSaved::Name(n) => match n.as_str() {
                "On" => Supersample::On,
                "Off" => Supersample::Off,
                _ => Supersample::Auto,
            },
        }
    }
}

/// How much of Sharpsight's upscaler goes into the mix with VSR's: half scored best
/// (docs/research.md), and the differences either side were too small to see.
pub const BLEND: f32 = 0.5;

impl Default for Upscale {
    fn default() -> Self {
        Self {
            upscaler: Upscaler::Sharpsight,
            family: Family::Auto,
            level: Level::High,
            ours_level: Level::Ultra,
            strength: 1.0,
            recover: 0.0,
            blend: 0.0,
            ours_supersample: Supersample::Auto,
            own_size: None,
        }
    }
}

impl Upscale {
    /// Sharpsight's upscaler saved as a source type (as earlier versions did) made the
    /// upscaler, with VSR back on Auto.
    pub fn settle(&mut self) {
        if self.family == Family::Sharpsight {
            self.upscaler = Upscaler::Sharpsight;
            self.ours_level = self.level;
            self.family = Family::Auto;
            self.level = Level::High;
        }
    }

    /// As the engine takes it: Sharpsight's upscaler as the family it runs instead of VSR's,
    /// at its own level, with VSR's mode kept for the own-size clean-up. (After Auto's
    /// resolved, which this replaces.)
    pub fn for_engine(&mut self) {
        if self.upscaler == Upscaler::Sharpsight && self.family != Family::Sharpsight {
            self.own_size = match self.family {
                Family::Bicubic => None,
                _ => Some(self.mode()),
            };
            self.family = Family::Sharpsight;
            self.level = self.ours_level;
        }
    }

    pub fn mode(&self) -> Mode {
        match self.family {
            // Resolved before it gets this far (see `Family::guess`).
            Family::Auto | Family::Standard => Mode::Standard(self.level),
            Family::HighBitrate => Mode::HighBitrate(self.level),
            Family::Streaming => Mode::Streaming(self.level),
            // Ours runs instead of VSR's upscaling (see the engine); VSR only cleans up at
            // the video's own size, when ours doesn't run.
            Family::Sharpsight => self.own_size.unwrap_or(Mode::Bicubic),
            Family::Bicubic => Mode::Bicubic,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RestoreKind {
    Off,
    /// Removes noise and grain.
    Denoise,
    /// Sharpens soft video.
    Deblur,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Restore {
    pub kind: RestoreKind,
    pub level: Level,
    pub strength: f32,
}

impl Default for Restore {
    fn default() -> Self {
        Self { kind: RestoreKind::Off, level: Level::Medium, strength: 1.0 }
    }
}

impl Restore {
    pub fn mode(&self) -> Option<Mode> {
        match self.kind {
            RestoreKind::Off => None,
            RestoreKind::Denoise => Some(Mode::Denoise(self.level)),
            RestoreKind::Deblur => Some(Mode::Deblur(self.level)),
        }
    }
}

/// How big VSR makes each frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OutputSize {
    /// Exactly the size the video is shown at, so nothing is scaled after VSR.
    Fit,
    /// A multiple of the video's size; the display then scales that to fit.
    Scale(f32),
    /// The next whole multiple of the video's size above the size shown (2x for 1080p on a
    /// 1440p screen), up to 4K, shrunk to fit; where it's shown at a whole multiple already,
    /// or that would pass 4K, as `Fit`.
    Supersample,
}

/// RTX HDR (TrueHDR): SDR video turned into HDR, for HDR displays.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hdr {
    pub enabled: bool,
    /// Sharpsight's own (kernels/hdr.cu, a formula, with these settings) rather than RTX
    /// HDR: on any GPU, without NVIDIA's SDK.
    pub ours: bool,
    pub contrast: u32,
    pub saturation: u32,
    pub middle_gray: u32,
    pub peak_nits: u32,
    pub debanding: bool,
}

impl Default for Hdr {
    fn default() -> Self {
        let t = TrueHdrTuning::default();
        Self {
            enabled: false,
            ours: false,
            contrast: t.contrast,
            saturation: t.saturation,
            middle_gray: t.middle_gray,
            peak_nits: t.peak_nits,
            debanding: t.debanding,
        }
    }
}

impl Hdr {
    pub fn tuning(&self) -> TrueHdrTuning {
        TrueHdrTuning {
            contrast: self.contrast,
            saturation: self.saturation,
            middle_gray: self.middle_gray,
            peak_nits: self.peak_nits,
            debanding: self.debanding,
        }
    }
}

impl Enhance {
    /// The same VSR settings, whether or not enhancement is on (presets don't hold RTX HDR's,
    /// which are kept as they are when one's chosen).
    pub fn same_as(&self, other: &Enhance) -> bool {
        let vsr = |e: &Enhance| Enhance {
            enabled: true,
            hdr: Hdr::default(),
            frame_gen: FrameGen::default(),
            auto: false,
            ..e.clone()
        };
        vsr(self) == vsr(other)
    }
}

/// A named set of enhancement settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub enhance: Enhance,
}

/// The presets offered before the user makes their own.
pub fn builtin_presets() -> Vec<Preset> {
    let p = |name: &str, f: &dyn Fn(&mut Enhance)| {
        let mut e = Enhance::default();
        f(&mut e);
        Preset { name: name.into(), enhance: e }
    };
    vec![
        p("Balanced", &|_| {}),
        // The best scored: VSR's best level with ours blended in (docs/research.md).
        p("Maximum quality", &|e| {
            e.upscale.upscaler = Upscaler::Vsr;
            e.upscale.level = Level::Ultra;
            e.upscale.blend = BLEND;
        }),
        p("Clean source (Blu-ray)", &|e| {
            e.upscale.upscaler = Upscaler::Vsr;
            e.upscale.family = Family::HighBitrate;
            e.upscale.level = Level::High;
        }),
        p("Low-bitrate stream", &|e| {
            e.upscale.upscaler = Upscaler::Vsr;
            e.upscale.family = Family::Streaming;
            e.upscale.level = Level::Ultra;
        }),
        p("Old, noisy video", &|e| {
            e.restore = Restore { kind: RestoreKind::Denoise, level: Level::High, strength: 1.0 };
        }),
        p("Soft video", &|e| {
            e.restore = Restore { kind: RestoreKind::Deblur, level: Level::Medium, strength: 0.7 };
        }),
        p("Light (laptop)", &|e| {
            e.upscale.ours_level = Level::High;
        }),
    ]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub enhance: Enhance,
    /// Presets saved by earlier versions: read, and made into profiles.
    #[serde(skip_serializing)]
    pub presets: Vec<Preset>,
    /// The user's profiles. The values of the one in use (`profile`) are the live ones
    /// (`enhance`, `deinterlace`, `hdr_output`, `picture.auto_crop`), and they're written
    /// back into it on saving or switching.
    pub profiles: Vec<Profile>,
    pub profile: String,
    /// The profile each file was last played with, by path (the most recent `RESUME_KEPT`).
    pub file_profiles: HashMap<String, FileProfile>,
    pub volume: f32,
    pub muted: bool,
    pub show_panel: bool,
    pub show_stats: bool,
    /// The before/after wipe.
    pub compare: bool,
    pub subtitles: crate::subs::SubSettings,
    /// Languages to play the sound in, most wanted first ("ja", "English"...).
    pub audio_languages: Vec<String>,
    /// Languages to read subtitles in, most wanted first.
    pub subtitle_languages: Vec<String>,
    pub subtitle_mode: SubMode,
    /// What was last picked by hand in each folder (a series, usually), by folder path.
    pub folders: HashMap<String, FolderChoice>,
    pub hdr_output: HdrOutput,
    pub deinterlace: Deinterlace,
    /// Playback speed, 0.1 to 4 (each run starts at 1).
    #[serde(skip, default = "one")]
    pub speed: f64,
    /// Sound later (positive) or earlier than the picture, seconds (each file starts at 0).
    #[serde(skip)]
    pub audio_delay: f64,
    /// Night mode: the sound's loud parts quieter and quiet parts louder.
    pub night: bool,
    /// Pick up each file where it was left.
    pub resume: bool,
    /// A video opened from outside (the file manager, say) while Sharpsight's open plays in
    /// the window that's open, not a new one.
    pub open_here: bool,
    /// The display has variable refresh (G-Sync, FreeSync) on: each frame's drawn when it's
    /// due, so the display refreshes then, rather than at its own fixed rate.
    pub variable_refresh: bool,
    /// In full screen, switch the display to a refresh rate that fits the video's frame rate.
    /// A source type chosen by hand carries on to the next videos (it becomes the profile's),
    /// rather than being for that video only.
    pub source_carries_on: bool,
    /// The panel's folded details: about the picture, and time by stage.
    pub show_details: bool,
    pub show_stages: bool,
    pub match_refresh: bool,
    /// Send Dolby and DTS undecoded to a receiver (Windows, at 1x).
    pub passthrough: bool,
    /// Ask GitHub once a day whether there's a newer release.
    pub check_updates: bool,
    /// When that was last asked (seconds since 1970).
    pub update_checked: u64,
    /// A release the user chose not to hear about again.
    pub skip_version: Option<String>,
    /// Where each file was left, by path (the most recent `RESUME_KEPT`).
    pub positions: HashMap<String, Resume>,
    /// Files opened, most recent first (those whose paths are text).
    pub recent: Vec<String>,
    /// The playlist, in order (paths that are text), and whether its drawer's out.
    pub playlist: Vec<String>,
    pub show_playlist: bool,
    /// Loop: the video (or, playing a playlist, the whole list) starts again at its end.
    pub repeat: bool,
    pub picture: Picture,
    pub shortcuts: crate::shortcuts::Shortcuts,
    /// What a screenshot's of.
    pub shot: crate::shot::ShotKind,
    /// Where screenshots go; None for the pictures folder's "Sharpsight".
    pub shot_folder: Option<std::path::PathBuf>,
    pub export: crate::export::ExportSettings,
}

/// The speeds faster and slower step through.
pub const SPEEDS: [f64; 14] = [0.1, 0.125, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0];

/// Zoom's range.
pub const ZOOM: (f32, f32) = (0.25, 8.0);

/// Shapes to show the picture at (None: the file's own).
pub const ASPECTS: [(&str, Option<f64>); 8] = [
    ("the file's own", None),
    ("4:3", Some(4.0 / 3.0)),
    ("16:9", Some(16.0 / 9.0)),
    ("1.85:1", Some(1.85)),
    ("2:1", Some(2.0)),
    ("2.35:1", Some(2.35)),
    ("2.39:1", Some(2.39)),
    ("1:1", Some(1.0)),
];

/// "1.5×".
pub fn speed_label(s: f64) -> String {
    let t = format!("{s:.3}");
    format!("{}×", t.trim_end_matches('0').trim_end_matches('.'))
}

/// "Sound 40 ms later".
pub fn delay_label(d: f64) -> String {
    let ms = (d * 1000.0).round() as i64;
    match ms {
        0 => "Sound in step (no delay)".into(),
        m if m > 0 => format!("Sound {m} ms later"),
        m => format!("Sound {} ms earlier", -m),
    }
}

fn one() -> f64 {
    1.0
}

/// What a profile holds: how the picture's made and shown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Look {
    pub enhance: Enhance,
    pub deinterlace: Deinterlace,
    pub hdr_output: HdrOutput,
    pub auto_crop: bool,
}

impl Default for Look {
    fn default() -> Self {
        Settings::default().look()
    }
}

/// A named look.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Profile {
    pub name: String,
    pub look: Look,
}

impl Default for Profile {
    fn default() -> Self {
        Self { name: DEFAULT_PROFILE.into(), look: Look::default() }
    }
}

/// The profile there is before the user makes their own.
pub const DEFAULT_PROFILE: &str = "Default";

/// The profile a file was played with.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FileProfile {
    pub name: String,
    /// When, as a count (bigger is later).
    pub used: u64,
    /// The source type chosen for this video by hand, over the profile's Auto.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Family>,
}

/// Where a file was left.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Resume {
    pub secs: f64,
    /// When it was left, as a count (bigger is later).
    pub used: u64,
}

/// How the picture's fitted to the window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Picture {
    /// The shape it's shown at: None for the file's own.
    #[serde(skip)]
    pub aspect: Option<f64>,
    /// Black bars found and cut off.
    pub auto_crop: bool,
    /// Scale beyond fitting (1: fitted), and where it's centred, as fractions of the
    /// picture off centre (-0.5 to 0.5). Each run starts fitted.
    #[serde(skip, default = "one_f32")]
    pub zoom: f32,
    #[serde(skip)]
    pub pan: (f32, f32),
}

fn one_f32() -> f32 {
    1.0
}

impl Default for Picture {
    fn default() -> Self {
        Self { aspect: None, auto_crop: false, zoom: 1.0, pan: (0.0, 0.0) }
    }
}

/// When pictures are treated as fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DeintMode {
    /// Interlaced pictures (as flagged, or combed though flagged progressive), each section
    /// handled as what it turns out to be: film, video or progressive.
    #[default]
    Auto,
    /// Pictures as they are.
    Off,
    /// Every picture as interlaced video, top field first unless flagged otherwise.
    Always,
}

/// Deinterlacing and inverse telecine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Deinterlace {
    pub mode: DeintMode,
    /// Find film (3:2 pulldown) and put its frames back together, rather than deinterlacing.
    pub film: bool,
    /// Interlaced video at the field rate (each field a frame: 50 or 59.94 a second), rather
    /// than the frame rate.
    pub field_rate: bool,
    /// Look for combing in pictures flagged progressive (files authored wrong).
    pub detect_combing: bool,
    /// Fill in moving parts from the fields either side, moved along their motion, rather
    /// than from within the field.
    pub motion: bool,
}

impl Default for Deinterlace {
    fn default() -> Self {
        Self { mode: DeintMode::Auto, film: true, field_rate: true, detect_combing: true, motion: true }
    }
}

/// How HDR video is shown.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HdrOutput {
    /// On a display in HDR mode, show HDR video in HDR (off: tone map it to SDR, as for an
    /// SDR display).
    pub use_hdr_display: bool,
    /// Compress highlights brighter than the display can show (BT.2390); off clips them.
    pub tone_map: bool,
    /// Measure each scene's brightness, rather than going by the file's metadata.
    pub measure: bool,
    /// On an SDR display, the HDR brightness (nits) shown as white: lower is brighter.
    pub sdr_white: f32,
    /// On an HDR display, the brightest it shows, nits (0: what it reports).
    pub display_peak: f32,
    /// On an HDR display, where SDR white is, nits, for the controls and subtitles (0:
    /// Windows' "SDR content brightness").
    pub hdr_sdr_white: f32,
}

impl Default for HdrOutput {
    fn default() -> Self {
        Self {
            use_hdr_display: true,
            tone_map: true,
            measure: true,
            sdr_white: 203.0,
            display_peak: 0.0,
            hdr_sdr_white: 0.0,
        }
    }
}

/// Folders remembered at most.
const FOLDERS_KEPT: usize = 500;
/// Files whose positions are remembered, at most.
const RESUME_KEPT: usize = 300;
/// Recent files listed.
pub const RECENT_KEPT: usize = 15;

impl Settings {
    fn folder_key(video: &Path) -> Option<String> {
        video.parent().map(|p| p.to_string_lossy().into_owned()).filter(|p| !p.is_empty())
    }

    pub fn folder_choice(&self, video: &Path) -> Option<&FolderChoice> {
        self.folders.get(&Self::folder_key(video)?)
    }

    /// Remembers a pick for `video`'s folder: `audio` and `subtitles` are languages (or
    /// "off" for subtitles); None leaves that part as it was.
    pub fn remember(&mut self, video: &Path, audio: Option<String>, subtitles: Option<String>) {
        let Some(key) = Self::folder_key(video) else { return };
        let used = self.folders.values().map(|f| f.used).max().unwrap_or(0) + 1;
        let entry = self.folders.entry(key).or_default();
        if audio.is_some() {
            entry.audio = audio;
        }
        if subtitles.is_some() {
            entry.subtitles = subtitles;
        }
        entry.used = used;
        while self.folders.len() > FOLDERS_KEPT {
            let Some(oldest) = self.folders.iter().min_by_key(|(_, f)| f.used).map(|(k, _)| k.clone()) else { break };
            self.folders.remove(&oldest);
        }
    }
}

impl Settings {
    /// The live values a profile holds.
    pub fn look(&self) -> Look {
        Look {
            enhance: self.enhance.clone(),
            deinterlace: self.deinterlace,
            hdr_output: self.hdr_output,
            auto_crop: self.picture.auto_crop,
        }
    }

    fn set_look(&mut self, l: &Look) {
        self.enhance = l.enhance.clone();
        self.deinterlace = l.deinterlace;
        self.hdr_output = l.hdr_output;
        self.picture.auto_crop = l.auto_crop;
    }

    /// After loading: a profile for the live values if there's none in use, and presets
    /// from earlier versions made into profiles. (The live values may differ from the
    /// profile's: changes not saved yet, kept from the last run.)
    pub fn settle_profiles(&mut self) {
        if self.profile.trim().is_empty() {
            self.profile = DEFAULT_PROFILE.into();
        }
        if !self.profiles.iter().any(|p| p.name == self.profile) {
            self.store_profile();
        }
        for p in std::mem::take(&mut self.presets) {
            if !self.profiles.iter().any(|q| q.name == p.name) {
                let look = Look { enhance: p.enhance, ..self.look() };
                self.profiles.push(Profile { name: p.name, look });
            }
        }
    }

    /// The live values written into the profile in use (made, if it's not there): Save.
    pub fn store_profile(&mut self) {
        let look = self.look();
        match self.profiles.iter_mut().find(|p| p.name == self.profile) {
            Some(p) => p.look = look,
            None => self.profiles.push(Profile { name: self.profile.clone(), look }),
        }
    }

    /// The profile in use, as saved.
    fn saved_look(&self) -> Option<&Look> {
        self.profiles.iter().find(|p| p.name == self.profile).map(|p| &p.look)
    }

    /// Whether the live values differ from the profile in use's (changes not saved). Video
    /// enhancement being on or off doesn't count: it's flicked on and off to compare.
    pub fn profile_changed(&self) -> bool {
        let Some(saved) = self.saved_look() else { return false };
        let mut live = self.look();
        live.enhance.enabled = saved.enhance.enabled;
        live != *saved
    }

    /// Back to the profile in use's saved values (enhancement on or off as it is).
    pub fn revert_profile(&mut self) {
        let Some(mut look) = self.saved_look().cloned() else { return };
        look.enhance.enabled = self.enhance.enabled;
        self.set_look(&look);
    }

    /// Switches to the profile `name`, its saved values (changes not saved to the one in
    /// use are dropped: the panel asks first). False if there's no such profile.
    pub fn use_profile(&mut self, name: &str) -> bool {
        if name == self.profile {
            return true;
        }
        let Some(look) = self.profiles.iter().find(|p| p.name == name).map(|p| p.look.clone()) else {
            return false;
        };
        self.set_look(&look);
        self.profile = name.into();
        true
    }

    /// A new profile, `name`, saved with the values in use (changed or not), and switched
    /// to; the one in use stays as it was saved. False if the name's empty or taken.
    pub fn new_profile(&mut self, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() || self.profiles.iter().any(|p| p.name == name) {
            return false;
        }
        self.profiles.push(Profile { name: name.into(), look: self.look() });
        self.profile = name.into();
        true
    }

    /// Renames the profile in use. False if the name's empty or taken.
    pub fn rename_profile(&mut self, name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() || self.profiles.iter().any(|p| p.name == name) {
            return false;
        }
        let old = std::mem::replace(&mut self.profile, name.into());
        for p in self.profiles.iter_mut().filter(|p| p.name == old) {
            p.name = name.into();
        }
        for f in self.file_profiles.values_mut().filter(|f| f.name == old) {
            f.name = name.into();
        }
        true
    }

    /// Deletes the profile in use, switching to the one before it. False for the last one.
    pub fn delete_profile(&mut self) -> bool {
        let Some(i) = self.profiles.iter().position(|p| p.name == self.profile) else { return false };
        if self.profiles.len() < 2 {
            return false;
        }
        let gone = self.profiles.remove(i);
        let next = self.profiles[i.saturating_sub(1)].clone();
        self.set_look(&next.look);
        self.profile = next.name;
        self.file_profiles.retain(|_, f| f.name != gone.name);
        true
    }

    /// The profile `video` was last played with, if it's still there.
    pub fn file_profile(&self, video: &Path) -> Option<&str> {
        let name = &self.file_profiles.get(&*video.to_string_lossy())?.name;
        self.profiles.iter().any(|p| &p.name == name).then_some(name.as_str())
    }

    /// Remembers `video` is played with the profile in use.
    /// The source type chosen by hand for `video`, if one was.
    pub fn file_source(&self, video: &Path) -> Option<Family> {
        // (Sharpsight's upscaler, chosen as a source type in earlier versions, isn't one.)
        self.file_profiles.get(&*video.to_string_lossy())?.source.filter(|f| *f != Family::Sharpsight)
    }

    /// Remembers (or with None, forgets) the source type chosen by hand for `video`.
    pub fn set_file_source(&mut self, video: &Path, source: Option<Family>) {
        let key = video.to_string_lossy().into_owned();
        if !self.file_profiles.contains_key(&key) {
            self.played_with_profile(video);
        }
        if let Some(f) = self.file_profiles.get_mut(&key) {
            f.source = source;
        }
    }

    pub fn played_with_profile(&mut self, video: &Path) {
        let used = self.file_profiles.values().map(|f| f.used).max().unwrap_or(0) + 1;
        let key = video.to_string_lossy().into_owned();
        let source = self.file_profiles.get(&key).and_then(|f| f.source);
        self.file_profiles.insert(key, FileProfile { name: self.profile.clone(), used, source });
        while self.file_profiles.len() > RESUME_KEPT {
            let Some(oldest) = self.file_profiles.iter().min_by_key(|(_, f)| f.used).map(|(k, _)| k.clone()) else {
                break;
            };
            self.file_profiles.remove(&oldest);
        }
    }

    /// Where `video` was left, if it's worth going back to.
    pub fn resume_at(&self, video: &Path) -> Option<f64> {
        let at = self.positions.get(&*video.to_string_lossy())?.secs;
        (self.resume && at > 0.0).then_some(at)
    }

    /// Remembers `video` was left at `secs`; None forgets it (watched to the end, or
    /// hardly started).
    pub fn left_at(&mut self, video: &Path, secs: Option<f64>) {
        let key = video.to_string_lossy().into_owned();
        let Some(secs) = secs else {
            self.positions.remove(&key);
            return;
        };
        let used = self.positions.values().map(|r| r.used).max().unwrap_or(0) + 1;
        self.positions.insert(key, Resume { secs, used });
        while self.positions.len() > RESUME_KEPT {
            let Some(oldest) = self.positions.iter().min_by_key(|(_, r)| r.used).map(|(k, _)| k.clone()) else {
                break;
            };
            self.positions.remove(&oldest);
        }
    }

    /// Puts `video` at the top of the recent files.
    pub fn opened(&mut self, video: &Path) {
        let Some(path) = video.to_str() else { return };
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_string());
        self.recent.truncate(RECENT_KEPT);
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enhance: Enhance::default(),
            presets: Vec::new(),
            profiles: Vec::new(),
            profile: DEFAULT_PROFILE.into(),
            file_profiles: HashMap::new(),
            volume: 1.0,
            muted: false,
            show_panel: true,
            show_stats: true,
            compare: false,
            subtitles: Default::default(),
            audio_languages: Vec::new(),
            subtitle_languages: Vec::new(),
            subtitle_mode: SubMode::default(),
            folders: HashMap::new(),
            hdr_output: HdrOutput::default(),
            deinterlace: Deinterlace::default(),
            speed: 1.0,
            audio_delay: 0.0,
            night: false,
            resume: true,
            open_here: true,
            variable_refresh: false,
            match_refresh: false,
            source_carries_on: false,
            show_details: false,
            show_stages: false,
            passthrough: false,
            check_updates: true,
            update_checked: 0,
            skip_version: None,
            positions: HashMap::new(),
            recent: Vec::new(),
            playlist: Vec::new(),
            show_playlist: false,
            repeat: false,
            picture: Picture::default(),
            shortcuts: Default::default(),
            shot: Default::default(),
            shot_folder: None,
            export: Default::default(),
        }
    }
}

pub fn config_dir() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("APPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")));
    base.unwrap_or_else(std::env::temp_dir).join(if cfg!(windows) { "Sharpsight" } else { "sharpsight" })
}

impl Settings {
    fn path() -> PathBuf {
        config_dir().join("settings.toml")
    }

    /// The saved settings, or the defaults (with a warning if the file is broken).
    pub fn load() -> Self {
        let path = Self::path();
        let mut settings: Self = match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                log::warn!("ignoring {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        };
        settings.settle_profiles();
        settings.enhance.upscale.settle();
        for p in &mut settings.profiles {
            p.look.enhance.upscale.settle();
        }
        settings
    }

    pub fn save(&self) {
        let path = Self::path();
        let write = || -> anyhow::Result<()> {
            std::fs::create_dir_all(config_dir())?;
            // Written aside, then moved over, so a crash mid-write can't lose the settings.
            let tmp = path.with_extension("toml.new");
            std::fs::write(&tmp, toml::to_string_pretty(self)?)?;
            std::fs::rename(&tmp, &path)?;
            Ok(())
        };
        if let Err(e) = write() {
            log::warn!("couldn't save settings to {}: {e:#}", path.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bits per pixel per frame for a bitrate at 1080p, 24 fps.
    fn bpp_1080p24(mbps: f64) -> Option<f64> {
        Some(mbps * 1e6 / (1920.0 * 1080.0 * 24.0))
    }

    #[test]
    fn source_type_is_guessed_from_the_bitrate() {
        // A Blu-ray: about 30 Mb/s of H.264.
        assert_eq!(Family::guess("h264", bpp_1080p24(30.0)).0, Family::HighBitrate);
        // A typical stream: 5 Mb/s, or 2 of AV1 (worth about 3.8 of H.264): Standard, which
        // scored better than Streaming even on far fewer bits.
        assert_eq!(Family::guess("h264", bpp_1080p24(5.0)).0, Family::Standard);
        assert_eq!(Family::guess("av1", bpp_1080p24(2.0)).0, Family::Standard);
        assert_eq!(Family::guess("h264", bpp_1080p24(0.5)).0, Family::Standard);
        // Between: 10 Mb/s of H.264, or 8 of HEVC.
        assert_eq!(Family::guess("h264", bpp_1080p24(10.0)).0, Family::Standard);
        assert_eq!(Family::guess("hevc", bpp_1080p24(8.0)).0, Family::Standard);
        // A UHD Blu-ray at its top rate: 4K24 HEVC at 100 Mb/s.
        let uhd = 100e6 / (3840.0 * 2160.0 * 24.0);
        assert_eq!(Family::guess("hevc", Some(uhd)).0, Family::HighBitrate);
        // A DVD: 720x480 MPEG-2 at 6 Mb/s, 30 fps; plenty of bits, but MPEG-2's.
        assert_eq!(Family::guess("mpeg2video", Some(6e6 / (720.0 * 480.0 * 29.97))).0, Family::Standard);
        // Mastering codecs whatever the rate, and Standard when nothing's known.
        assert_eq!(Family::guess("prores", None).0, Family::HighBitrate);
        assert_eq!(Family::guess("h264", None).0, Family::Standard);
        assert_eq!(Family::guess("h264", Some(f64::NAN)).0, Family::Standard);
    }

    #[test]
    fn sharpsight_saved_as_a_source_type_becomes_the_upscaler() {
        let old = "[enhance.upscale]\nfamily = \"Sharpsight\"\nlevel = \"High\"\n";
        let mut s: Settings = toml::from_str(old).unwrap();
        s.enhance.upscale.upscaler = Upscaler::Vsr;
        s.enhance.upscale.settle();
        let u = s.enhance.upscale;
        assert_eq!((u.upscaler, u.family, u.ours_level), (Upscaler::Sharpsight, Family::Auto, Level::High));
        let mut e = u;
        e.for_engine();
        assert_eq!((e.family, e.level), (Family::Sharpsight, Level::High));
        // VSR as the upscaler: left as it is.
        let mut v = Upscale { upscaler: Upscaler::Vsr, family: Family::HighBitrate, ..Upscale::default() };
        v.for_engine();
        assert_eq!(v.family, Family::HighBitrate);
        // Supersample: earlier versions' true and false, and the names.
        let read =
            |t: &str| toml::from_str::<Settings>(&format!("[enhance.upscale]\nours_supersample = {t}\n")).unwrap();
        assert_eq!(read("true").enhance.upscale.ours_supersample, Supersample::On);
        assert_eq!(read("false").enhance.upscale.ours_supersample, Supersample::Auto);
        assert_eq!(read("\"Off\"").enhance.upscale.ours_supersample, Supersample::Off);
        let saved = toml::to_string(&read("\"Off\"")).unwrap();
        assert_eq!(toml::from_str::<Settings>(&saved).unwrap().enhance.upscale.ours_supersample, Supersample::Off);
        assert!(Supersample::Auto.applies((1080, 1920)) != cfg!(target_os = "macos"));
        assert!(!Supersample::Auto.applies((3840, 2160)));
        // Sharpsight's the default, at Ultra.
        let d = Upscale::default();
        assert_eq!((d.upscaler, d.ours_level), (Upscaler::Sharpsight, Level::Ultra));
    }

    #[test]
    fn a_videos_own_source_type_is_kept() {
        let mut s = Settings::default();
        let a = Path::new("a.mkv");
        s.played_with_profile(a);
        assert_eq!(s.file_source(a), None);
        s.set_file_source(a, Some(Family::Streaming));
        // Played again later: still its own.
        s.played_with_profile(a);
        assert_eq!(s.file_source(a), Some(Family::Streaming));
        s.set_file_source(a, None);
        assert_eq!(s.file_source(a), None);
        // Chosen for a video not yet remembered.
        let b = Path::new("b.mkv");
        s.set_file_source(b, Some(Family::HighBitrate));
        assert_eq!(s.file_source(b), Some(Family::HighBitrate));
        assert_eq!(Settings::default().enhance.upscale.family, Family::Auto);
    }

    #[test]
    fn streaming_has_two_levels() {
        let f = Family::Streaming;
        assert_eq!(f.levels().len(), 2);
        assert_eq!(f.level_name(Level::Low), "Low/Medium");
        assert_eq!(f.level_name(Level::Medium), "Low/Medium");
        assert_eq!(f.level_name(Level::High), "High/Ultra");
        assert_eq!(f.level_name(Level::Ultra), "High/Ultra");
        for l in Level::ALL {
            assert_eq!(Family::Standard.levels()[Family::Standard.step(l)].0, l);
        }
    }

    #[test]
    fn round_trips() {
        let mut s = Settings::default();
        s.night = true;
        s.enhance.restore.kind = RestoreKind::Deblur;
        s.enhance.output = OutputSize::Scale(2.5);
        s.settle_profiles();
        assert!(s.new_profile("mine"));
        s.played_with_profile(Path::new("/v/a.mkv"));
        let text = toml::to_string_pretty(&s).unwrap();
        assert_eq!(toml::from_str::<Settings>(&text).unwrap(), s);
    }

    #[test]
    fn missing_fields_take_defaults() {
        let s: Settings = toml::from_str("volume = 0.5\n[enhance]\nenabled = false\n").unwrap();
        assert_eq!(s.volume, 0.5);
        assert!(!s.enhance.enabled);
        assert_eq!(s.enhance.upscale, Upscale::default());
    }

    #[test]
    fn profiles_keep_their_own_values() {
        let mut s = Settings::default();
        s.settle_profiles();
        assert_eq!(s.profiles.len(), 1);
        s.enhance.sharpen = 0.3;
        s.store_profile();
        assert!(s.new_profile("Anime"));
        assert!(!s.new_profile("Anime"), "a taken name");
        assert!(!s.new_profile("  "), "an empty name");
        assert!(!s.profile_changed());
        s.enhance.sharpen = 0.8;
        s.picture.auto_crop = true;
        assert!(s.profile_changed());
        s.store_profile();
        assert!(!s.profile_changed(), "saved");
        assert!(s.use_profile(DEFAULT_PROFILE));
        assert_eq!((s.enhance.sharpen, s.picture.auto_crop), (0.3, false));
        assert!(s.use_profile("Anime"));
        assert_eq!((s.enhance.sharpen, s.picture.auto_crop), (0.8, true));
        assert!(!s.use_profile("Nope"));
        // Changes not saved: dropped by switching, gone back on by Revert.
        s.enhance.sharpen = 0.1;
        assert!(s.use_profile(DEFAULT_PROFILE) && s.use_profile("Anime"));
        assert_eq!(s.enhance.sharpen, 0.8);
        s.enhance.sharpen = 0.1;
        s.enhance.enabled = false;
        s.revert_profile();
        assert_eq!((s.enhance.sharpen, s.enhance.enabled), (0.8, false), "on or off stays");
        s.enhance.enabled = true;
        assert!(!s.profile_changed());
        s.enhance.enabled = false;
        assert!(!s.profile_changed(), "turning enhancement off isn't a change to save");
        s.enhance.enabled = true;
        // Read back, changes not saved are still there, still not saved.
        s.enhance.sharpen = 0.9;
        let mut back: Settings = toml::from_str(&toml::to_string_pretty(&s).unwrap()).unwrap();
        back.settle_profiles();
        assert_eq!(back.profile, "Anime");
        assert_eq!(back.enhance.sharpen, 0.9);
        assert!(back.profile_changed());
        assert!(back.use_profile(DEFAULT_PROFILE));
        assert_eq!(back.enhance.sharpen, 0.3);
        // A new profile takes the changes; the one it came from stays as saved.
        back.enhance.sharpen = 0.6;
        assert!(back.new_profile("Film"));
        assert!(!back.profile_changed());
        assert!(back.use_profile(DEFAULT_PROFILE));
        assert_eq!(back.enhance.sharpen, 0.3);
    }

    #[test]
    fn files_remember_their_profile() {
        let mut s = Settings::default();
        s.settle_profiles();
        let (a, b) = (Path::new("/v/a.mkv"), Path::new("/v/b.mkv"));
        s.played_with_profile(a);
        assert!(s.new_profile("Film"));
        s.played_with_profile(b);
        assert_eq!(s.file_profile(a), Some(DEFAULT_PROFILE));
        assert_eq!(s.file_profile(b), Some("Film"));
        assert_eq!(s.file_profile(Path::new("/v/new.mkv")), None);
        assert!(s.rename_profile("Films"));
        assert_eq!(s.file_profile(b), Some("Films"));
        // Deleted: back to the one before, and the files that used it forget it.
        assert!(s.delete_profile());
        assert_eq!(s.profile, DEFAULT_PROFILE);
        assert_eq!(s.file_profile(b), None);
        assert!(!s.delete_profile(), "the last one stays");
        for i in 0..RESUME_KEPT + 5 {
            s.played_with_profile(Path::new(&format!("/v/{i}.mkv")));
        }
        assert_eq!(s.file_profiles.len(), RESUME_KEPT);
    }

    #[test]
    fn old_presets_become_profiles() {
        let mut s = Settings::default();
        let e = Enhance { sharpen: 0.5, ..Enhance::default() };
        s.presets.push(Preset { name: "Mine".into(), enhance: e });
        s.settle_profiles();
        assert!(s.presets.is_empty());
        assert!(s.use_profile("Mine"));
        assert_eq!(s.enhance.sharpen, 0.5);
        assert!(!toml::to_string(&s).unwrap().contains("[[presets]]"));
    }

    #[test]
    fn positions_and_recent_files() {
        let mut s = Settings::default();
        let (a, b) = (Path::new("/v/a.mkv"), Path::new("/v/b.mkv"));
        s.left_at(a, Some(61.5));
        assert_eq!(s.resume_at(a), Some(61.5));
        assert_eq!(s.resume_at(b), None);
        s.left_at(a, None);
        assert_eq!(s.resume_at(a), None);
        for i in 0..RESUME_KEPT + 5 {
            s.left_at(Path::new(&format!("/v/{i}")), Some(10.0));
        }
        assert_eq!(s.positions.len(), RESUME_KEPT);
        assert_eq!(s.resume_at(Path::new("/v/0")), None, "the oldest goes first");
        s.opened(a);
        s.opened(b);
        s.opened(a);
        assert_eq!(s.recent, ["/v/a.mkv", "/v/b.mkv"]);
        // Kept between runs, but speed, delay and zoom aren't.
        s.speed = 2.0;
        s.picture.zoom = 3.0;
        let back: Settings = toml::from_str(&toml::to_string_pretty(&s).unwrap()).unwrap();
        assert_eq!(back.recent, s.recent);
        assert_eq!(back.positions, s.positions);
        assert_eq!((back.speed, back.picture.zoom), (1.0, 1.0));
    }

    #[test]
    fn presets_are_distinct() {
        let p = builtin_presets();
        for (i, a) in p.iter().enumerate() {
            for b in &p[i + 1..] {
                assert_ne!(a.enhance, b.enhance, "{} and {}", a.name, b.name);
            }
        }
    }

    #[test]
    fn frame_gen_fills_the_refresh_rate() {
        let f = FrameGen { enabled: true, ..FrameGen::default() };
        let m = |fps, hz| f.multiplier(fps, hz, 1.0, 8);
        assert_eq!(m(60.0, 120.0), 2);
        assert_eq!(m(59.94, 120.0), 2);
        // Near enough: a frame dropped every few seconds beats none made.
        assert_eq!(m(60.0, 119.88), 2);
        assert_eq!(m(24.0, 144.0), 6);
        // 24 on 60 Hz: a picture every refresh, two and a half a frame.
        assert_eq!(f.rate(23.976, 60.0, 1.0, 8), Some(60.0));
        assert!(!whole_multiple(60.0, 23.976));
        assert!(whole_multiple(119.88, 59.94));
        assert_eq!(m(60.0, 60.0), 1);
        assert_eq!(m(10.0, 240.0), 8);
        assert_eq!(FrameGen::default().multiplier(24.0, 144.0, 1.0, 8), 1);
    }

    #[test]
    fn frame_gen_targets() {
        let t = |target| FrameGen { enabled: true, target, ..FrameGen::default() };
        // 24 fps on 240 Hz, up to 60: 60.
        assert_eq!(t(FrameGenTarget::Fps60).rate(24.0, 240.0, 1.0, 8), Some(60.0));
        // A quarter speed on 240 Hz: 6 frames a second as played, 60 shown, which in the
        // video's time is 240.
        assert_eq!(t(FrameGenTarget::Fps60).rate(24.0, 960.0, 0.25, 16), Some(240.0));
        // Twice the video's, but no more than the display.
        assert_eq!(t(FrameGenTarget::Double).rate(30.0, 144.0, 1.0, 8), Some(60.0));
        assert_eq!(t(FrameGenTarget::Double).rate(100.0, 144.0, 1.0, 8), Some(144.0));
        // 60 fps video, up to 60: nothing to make.
        assert_eq!(t(FrameGenTarget::Fps60).rate(60.0, 144.0, 1.0, 8), None);
        // A tenth of the speed on 60 Hz (600 a second in the video's time), with room for 20
        // a frame of 13.75 fps (275): 200, each picture up three refreshes.
        assert_eq!(t(FrameGenTarget::Display).rate(13.75, 600.0, 0.1, 20), Some(200.0));
    }
}
