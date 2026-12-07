//! A file's audio and subtitle tracks (its own streams, and subtitle files beside it), their
//! labels for the menus, and which to play: from the user's preferred languages, what they
//! last picked for the same folder (a series, usually), and the file's own flags.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sharpsight_media::{MediaInfo, StreamInfo, StreamKind};
use sharpsight_subs::language::{self, LangCode};
use sharpsight_subs::sidecar::{self, Sidecar};

/// Where a track comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    Stream(usize),
    File(PathBuf),
}

#[derive(Clone, Debug)]
pub struct Track {
    pub origin: Origin,
    pub language: Option<LangCode>,
    /// "English · AC-3 5.1", "Japanese (Signs & songs) · ASS".
    pub label: String,
    pub forced: bool,
    pub default: bool,
    pub commentary: bool,
    pub hearing_impaired: bool,
    /// Subtitles as pictures (PGS, VobSub), rather than text.
    pub bitmap: bool,
}

impl Track {
    pub fn stream(&self) -> Option<usize> {
        match self.origin {
            Origin::Stream(s) => Some(s),
            Origin::File(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChapterMark {
    /// Seconds, as positions (from the file's start).
    pub start: f64,
    pub title: String,
}

#[derive(Clone, Debug, Default)]
pub struct Tracks {
    pub audio: Vec<Track>,
    pub subtitles: Vec<Track>,
    pub chapters: Vec<ChapterMark>,
}

/// When subtitles come on by themselves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SubMode {
    /// Only if the file says so (forced subtitles, for foreign dialogue).
    Off,
    /// Forced subtitles in the sound's language, always.
    ForcedOnly,
    /// Full subtitles when the sound isn't in a language you want subtitles in (so a
    /// Japanese film gets English subtitles, an English one only forced).
    #[default]
    Auto,
    /// Full subtitles in a preferred language whenever there are some.
    Always,
}

/// What was last picked by hand for a folder's files.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FolderChoice {
    /// The sound's language.
    pub audio: Option<String>,
    /// The subtitles' language, "off", or "on" (a track with no language: shown,
    /// whatever it's in).
    pub subtitles: Option<String>,
    /// For forgetting the oldest.
    pub used: u64,
}

impl Tracks {
    /// `start` is the file's start time (chapter times are given relative to it).
    pub fn new(info: &MediaInfo, video: &Path, start: f64) -> Self {
        let streams = |kind| info.streams.iter().filter(move |s: &&StreamInfo| s.kind == kind);
        let audio = streams(StreamKind::Audio).map(stream_track).collect();
        let mut subtitles: Vec<Track> = streams(StreamKind::Subtitle).map(stream_track).collect();
        subtitles.extend(sidecar::find(video).into_iter().map(file_track));
        let chapters = info
            .chapters
            .iter()
            .enumerate()
            .map(|(i, c)| ChapterMark {
                start: (c.start - start).max(0.0),
                title: c.title.clone().filter(|t| !t.trim().is_empty()).unwrap_or_else(|| format!("Chapter {}", i + 1)),
            })
            .collect();
        Self { audio, subtitles, chapters }
    }

    /// Which audio track to play: the folder's last pick, else the first preferred
    /// language, else the file's default, else the first.
    pub fn choose_audio(&self, preferred: &[String], folder: Option<&FolderChoice>) -> Option<usize> {
        if self.audio.is_empty() {
            return None;
        }
        let langs = wanted(folder.and_then(|f| f.audio.as_deref()), preferred);
        for l in &langs {
            let matching = |t: &&Track| t.language.as_ref().is_some_and(|tl| tl.matches(l));
            // Not the commentary, if there's another.
            if let Some(i) = position(&self.audio, |t| matching(t) && !t.commentary).or(position(&self.audio, matching))
            {
                return Some(i);
            }
        }
        position(&self.audio, |t| t.default && !t.commentary).or(Some(0))
    }

    /// Which subtitles to show, given the sound's language.
    pub fn choose_subtitles(
        &self,
        preferred: &[String],
        mode: SubMode,
        audio: Option<&LangCode>,
        folder: Option<&FolderChoice>,
    ) -> Option<usize> {
        let subs = &self.subtitles;
        let has = |t: &Track, l: &LangCode| t.language.as_ref().is_some_and(|tl| tl.matches(l));
        // Forced subtitles for the sound's language (or with none given).
        let forced = || {
            position(subs, |t| t.forced && audio.is_some_and(|a| has(t, a)))
                .or(position(subs, |t| t.forced && t.language.is_none()))
        };
        // Full subtitles in one of these languages, not the hearing-impaired kind if
        // there's another.
        let full = |langs: &[LangCode]| {
            langs.iter().find_map(|l| {
                position(subs, |t| !t.forced && !t.hearing_impaired && has(t, l))
                    .or(position(subs, |t| !t.forced && has(t, l)))
            })
        };
        match folder.and_then(|f| f.subtitles.as_deref()) {
            Some("off") => return forced(),
            Some("on") => {
                // A track with no language was picked: one like it, else the file's
                // default, else the first (not forced, all three).
                if let Some(i) = position(subs, |t| !t.forced && t.language.is_none())
                    .or(position(subs, |t| !t.forced && t.default))
                    .or(position(subs, |t| !t.forced))
                {
                    return Some(i);
                }
            }
            Some(l) => {
                if let Some(code) = language::normalize(l)
                    && let Some(i) = full(&[code])
                {
                    return Some(i);
                }
            }
            None => {}
        }
        let langs = wanted(None, preferred);
        match mode {
            SubMode::Off | SubMode::ForcedOnly => forced(),
            SubMode::Auto => {
                let understood = audio.is_some_and(|a| langs.iter().any(|l| l.matches(a)));
                if understood || langs.is_empty() { forced() } else { full(&langs).or_else(forced) }
            }
            SubMode::Always => full(&langs).or_else(forced).or_else(|| {
                // No languages given: the file's default, or the first.
                if langs.is_empty() { position(subs, |t| t.default).or((!subs.is_empty()).then_some(0)) } else { None }
            }),
        }
    }

    /// The chapter `pos` is in, if any.
    pub fn chapter_at(&self, pos: f64) -> Option<usize> {
        self.chapters.iter().rposition(|c| c.start <= pos + 0.01)
    }
}

fn position(tracks: &[Track], f: impl Fn(&&Track) -> bool) -> Option<usize> {
    tracks.iter().position(|t| f(&t))
}

/// `first`, then `rest`, as languages (unknown ones left out).
fn wanted(first: Option<&str>, rest: &[String]) -> Vec<LangCode> {
    first.into_iter().chain(rest.iter().map(String::as_str)).filter_map(language::normalize).collect()
}

fn stream_track(s: &StreamInfo) -> Track {
    let language = s.language.as_deref().and_then(language::normalize);
    let mut label = language.as_ref().map_or("Unknown language".to_string(), |l| l.display_name());
    // A title that says more than the language does.
    if let Some(t) = s.title.as_deref().map(str::trim).filter(|t| !t.is_empty())
        && !t.eq_ignore_ascii_case(&label)
    {
        if language.is_none() || t.to_lowercase().contains(&label.to_lowercase()) {
            label = t.to_string();
        } else {
            label = format!("{label} ({t})");
        }
    }
    let mut details = vec![codec_name(&s.codec)];
    if let Some(a) = &s.audio {
        let ch = channels(&a.channel_layout, a.channels);
        // Not twice ("Japanese 5.1 · AC-3 5.1").
        if !label.split_whitespace().any(|w| w.eq_ignore_ascii_case(&ch)) {
            details.push(ch);
        }
    }
    label = format!("{label} · {}", details.join(" "));
    let d = s.disposition;
    for (on, word) in [(d.forced, "forced"), (d.hearing_impaired, "SDH"), (d.commentary, "commentary")] {
        if on && !label.to_lowercase().contains(word.to_lowercase().as_str()) {
            label.push_str(&format!(" [{word}]"));
        }
    }
    Track {
        origin: Origin::Stream(s.index),
        language,
        label,
        forced: d.forced,
        default: d.default,
        commentary: d.commentary,
        hearing_impaired: d.hearing_impaired,
        bitmap: s.subtitle.as_ref().is_some_and(|t| t.bitmap),
    }
}

fn file_track(s: Sidecar) -> Track {
    let name = s.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut label = s.language.as_ref().map_or("Unknown language".to_string(), |l| l.display_name());
    label = format!("{label} · {name}");
    for (on, word) in [(s.forced, "forced"), (s.hearing_impaired, "SDH")] {
        if on {
            label.push_str(&format!(" [{word}]"));
        }
    }
    Track {
        bitmap: !s.format.is_text(),
        origin: Origin::File(s.path),
        language: s.language,
        label,
        forced: s.forced,
        default: false,
        commentary: false,
        hearing_impaired: s.hearing_impaired,
    }
}

fn codec_name(codec: &str) -> String {
    match codec {
        "aac" => "AAC",
        "ac3" => "AC-3",
        "eac3" => "E-AC-3",
        "dts" => "DTS",
        "truehd" => "TrueHD",
        "mlp" => "MLP",
        "flac" => "FLAC",
        "opus" => "Opus",
        "vorbis" => "Vorbis",
        "mp3" => "MP3",
        "mp2" => "MP2",
        "alac" => "ALAC",
        "subrip" | "srt" => "SRT",
        "ass" | "ssa" => "ASS",
        "webvtt" => "WebVTT",
        "mov_text" => "Text",
        "hdmv_pgs_subtitle" => "PGS",
        "dvd_subtitle" => "VobSub",
        "dvb_subtitle" => "DVB",
        c if c.starts_with("pcm_") => "PCM",
        c => return c.to_uppercase(),
    }
    .to_string()
}

fn channels(layout: &str, n: u32) -> String {
    match layout {
        "mono" => "mono".into(),
        "stereo" => "stereo".into(),
        l if !l.is_empty() => l.split('(').next().unwrap_or(l).to_string(),
        _ => format!("{n} ch"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(lang: Option<&str>, forced: bool, default: bool) -> Track {
        Track {
            origin: Origin::Stream(0),
            language: lang.and_then(language::normalize),
            label: String::new(),
            forced,
            default,
            commentary: false,
            hearing_impaired: false,
            bitmap: false,
        }
    }

    fn prefs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn audio_by_preference_then_default() {
        let tracks =
            Tracks { audio: vec![t(Some("eng"), false, false), t(Some("jpn"), false, true)], ..Default::default() };
        assert_eq!(tracks.choose_audio(&prefs(&["ja", "en"]), None), Some(1));
        assert_eq!(tracks.choose_audio(&prefs(&["English"]), None), Some(0));
        assert_eq!(tracks.choose_audio(&prefs(&["fr"]), None), Some(1));
        assert_eq!(tracks.choose_audio(&[], None), Some(1));
        let folder = FolderChoice { audio: Some("eng".into()), ..Default::default() };
        assert_eq!(tracks.choose_audio(&prefs(&["ja"]), Some(&folder)), Some(0));
    }

    #[test]
    fn commentary_comes_last() {
        let mut c = t(Some("eng"), false, false);
        c.commentary = true;
        let tracks = Tracks { audio: vec![c, t(Some("eng"), false, false)], ..Default::default() };
        assert_eq!(tracks.choose_audio(&prefs(&["en"]), None), Some(1));
    }

    #[test]
    fn subtitles_auto() {
        let subs = vec![t(Some("eng"), true, false), t(Some("eng"), false, false), t(Some("fre"), false, false)];
        let tracks = Tracks { subtitles: subs, ..Default::default() };
        let en = language::normalize("en");
        let ja = language::normalize("ja");
        // Sound in English, which we read: just the forced ones.
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Auto, en.as_ref(), None), Some(0));
        // Sound in Japanese: full English.
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Auto, ja.as_ref(), None), Some(1));
        assert_eq!(tracks.choose_subtitles(&prefs(&["fr", "en"]), SubMode::Always, en.as_ref(), None), Some(2));
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Off, ja.as_ref(), None), None);
        let off = FolderChoice { subtitles: Some("off".into()), ..Default::default() };
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Always, ja.as_ref(), Some(&off)), None);
        let fr = FolderChoice { subtitles: Some("fr".into()), ..Default::default() };
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Off, ja.as_ref(), Some(&fr)), Some(2));
    }

    #[test]
    fn subtitles_with_no_language() {
        let subs = vec![t(Some("eng"), true, false), t(Some("eng"), false, false), t(None, false, false)];
        let tracks = Tracks { subtitles: subs, ..Default::default() };
        let en = language::normalize("en");
        let on = FolderChoice { subtitles: Some("on".into()), ..Default::default() };
        // Picked before: shown even with the sound in a language that's read.
        assert_eq!(tracks.choose_subtitles(&prefs(&["en"]), SubMode::Auto, en.as_ref(), Some(&on)), Some(2));
        // None without a language here: a full track anyway.
        let labelled =
            Tracks { subtitles: vec![t(Some("eng"), true, false), t(Some("eng"), false, false)], ..Default::default() };
        assert_eq!(labelled.choose_subtitles(&prefs(&["en"]), SubMode::Off, en.as_ref(), Some(&on)), Some(1));
        // Nothing but forced: as Auto would.
        let forced = Tracks { subtitles: vec![t(Some("eng"), true, false)], ..Default::default() };
        assert_eq!(forced.choose_subtitles(&prefs(&["en"]), SubMode::Auto, en.as_ref(), Some(&on)), Some(0));
    }

    #[test]
    fn labels() {
        let s = StreamInfo {
            index: 2,
            kind: StreamKind::Audio,
            codec: "ac3".into(),
            language: Some("jpn".into()),
            title: Some("Japanese 5.1".into()),
            audio: Some(sharpsight_media::AudioInfo {
                sample_rate: 48000,
                channels: 6,
                channel_layout: "5.1(side)".into(),
            }),
            ..Default::default()
        };
        assert_eq!(stream_track(&s).label, "Japanese 5.1 · AC-3");
        let s = StreamInfo { title: Some("Director's commentary".into()), ..s };
        assert_eq!(stream_track(&s).label, "Japanese (Director's commentary) · AC-3 5.1");
        assert_eq!(channels("", 3), "3 ch");
    }
}
