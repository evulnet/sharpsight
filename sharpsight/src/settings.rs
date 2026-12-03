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
}

impl Default for Enhance {
    fn default() -> Self {
        Self {
            enabled: true,
            upscale: Upscale::default(),
            restore: Restore::default(),
            output: OutputSize::Fit,
            hdr: Hdr::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    /// VSR's default: upscaling that also cleans up compression.
    Standard,
    /// For clean sources (Blu-ray remuxes, lossless): keeps fine detail and grain.
    HighBitrate,
    /// For heavily compressed streams and old web video.
    Streaming,
    /// Plain bicubic (no AI), to compare against.
    Bicubic,
}

impl Family {
    pub const ALL: [Family; 4] = [Family::Standard, Family::HighBitrate, Family::Streaming, Family::Bicubic];

    pub fn label(self) -> &'static str {
        match self {
            Family::Standard => "Standard",
            Family::HighBitrate => "High bitrate",
            Family::Streaming => "Streaming",
            Family::Bicubic => "Bicubic (no AI)",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            Family::Standard => "VSR's default: upscales and cleans up compression artefacts.",
            Family::HighBitrate => "For clean sources (Blu-ray, high-bitrate files): keeps fine detail and film grain.",
            Family::Streaming => {
                "For heavily compressed video (low-bitrate streams, old web video): removes blocking more \
                 aggressively. Only two levels; Low and Medium are the same, as are High and Ultra."
            }
            Family::Bicubic => "Plain bicubic scaling, with no AI: to compare against.",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Upscale {
    pub family: Family,
    pub level: Level,
    /// How strongly VSR's enhancement is applied, 0 to 1.
    pub strength: f32,
}

impl Default for Upscale {
    fn default() -> Self {
        Self { family: Family::Standard, level: Level::High, strength: 1.0 }
    }
}

impl Upscale {
    pub fn mode(&self) -> Mode {
        match self.family {
            Family::Standard => Mode::Standard(self.level),
            Family::HighBitrate => Mode::HighBitrate(self.level),
            Family::Streaming => Mode::Streaming(self.level),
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
}

/// RTX HDR (TrueHDR): SDR video turned into HDR, for HDR displays.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Hdr {
    pub enabled: bool,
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
        let vsr = |e: &Enhance| Enhance { enabled: true, hdr: Hdr::default(), ..e.clone() };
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
        p("Maximum quality", &|e| e.upscale.level = Level::Ultra),
        p("Clean source (Blu-ray)", &|e| {
            e.upscale.family = Family::HighBitrate;
            e.upscale.level = Level::High;
        }),
        p("Low-bitrate stream", &|e| {
            e.upscale.family = Family::Streaming;
            e.upscale.level = Level::Ultra;
        }),
        p("Old, noisy video", &|e| {
            e.restore = Restore { kind: RestoreKind::Denoise, level: Level::High, strength: 1.0 };
            e.upscale.level = Level::High;
        }),
        p("Soft video", &|e| {
            e.restore = Restore { kind: RestoreKind::Deblur, level: Level::Medium, strength: 0.7 };
        }),
        p("Light (laptop)", &|e| {
            e.upscale.level = Level::Low;
        }),
    ]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub enhance: Enhance,
    /// The user's own presets (the built-in ones aren't stored).
    pub presets: Vec<Preset>,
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

impl Default for Settings {
    fn default() -> Self {
        Self {
            enhance: Enhance::default(),
            presets: Vec::new(),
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
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).unwrap_or_else(|e| {
                log::warn!("ignoring {}: {e}", path.display());
                Self::default()
            }),
            Err(_) => Self::default(),
        }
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

    #[test]
    fn round_trips() {
        let mut s = Settings::default();
        s.enhance.restore.kind = RestoreKind::Deblur;
        s.enhance.output = OutputSize::Scale(2.5);
        s.presets.push(Preset { name: "mine".into(), enhance: s.enhance.clone() });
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
    fn presets_are_distinct() {
        let p = builtin_presets();
        for (i, a) in p.iter().enumerate() {
            for b in &p[i + 1..] {
                assert_ne!(a.enhance, b.enhance, "{} and {}", a.name, b.name);
            }
        }
    }
}
