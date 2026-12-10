//! Keyboard shortcuts: what each key does, from a preset (Sharpsight's own, or MPC-HC's
//! defaults) with the user's own changes on top.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use winit::event::KeyEvent;
use winit::keyboard::{Key, KeyLocation, NamedKey};

/// Something a key can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Act {
    PlayPause,
    BackSmall,
    ForwardSmall,
    Back,
    Forward,
    BackLarge,
    ForwardLarge,
    StepBack,
    StepForward,
    GoToStart,
    PreviousChapter,
    NextChapter,
    Slower,
    Faster,
    NormalSpeed,
    VolumeUp,
    VolumeDown,
    Mute,
    AudioEarlier,
    AudioLater,
    Night,
    NextAudio,
    NextSubtitles,
    SubtitlesEarlier,
    SubtitlesLater,
    Fullscreen,
    LeaveFullscreen,
    Panel,
    Vsr,
    Compare,
    HoldOriginal,
    Open,
    Screenshot,
    /// Export the open video (or its marked part).
    Export,
    /// The marked part's start and end, for exporting.
    MarkIn,
    MarkOut,
    ZoomIn,
    ZoomOut,
    ZoomReset,
    PanLeft,
    PanRight,
    PanUp,
    PanDown,
    NextAspect,
    AutoCrop,
    Crop,
    Playlist,
    Loop,
    NextInList,
    PreviousInList,
    Quit,
}

impl Act {
    pub const ALL: [Act; 51] = [
        Act::PlayPause,
        Act::BackSmall,
        Act::ForwardSmall,
        Act::Back,
        Act::Forward,
        Act::BackLarge,
        Act::ForwardLarge,
        Act::StepBack,
        Act::StepForward,
        Act::GoToStart,
        Act::PreviousChapter,
        Act::NextChapter,
        Act::Slower,
        Act::Faster,
        Act::NormalSpeed,
        Act::VolumeUp,
        Act::VolumeDown,
        Act::Mute,
        Act::AudioEarlier,
        Act::AudioLater,
        Act::Night,
        Act::NextAudio,
        Act::NextSubtitles,
        Act::SubtitlesEarlier,
        Act::SubtitlesLater,
        Act::Fullscreen,
        Act::LeaveFullscreen,
        Act::Panel,
        Act::Vsr,
        Act::Compare,
        Act::HoldOriginal,
        Act::Open,
        Act::Screenshot,
        Act::Export,
        Act::MarkIn,
        Act::MarkOut,
        Act::ZoomIn,
        Act::ZoomOut,
        Act::ZoomReset,
        Act::PanLeft,
        Act::PanRight,
        Act::PanUp,
        Act::PanDown,
        Act::NextAspect,
        Act::AutoCrop,
        Act::Crop,
        Act::Playlist,
        Act::Loop,
        Act::NextInList,
        Act::PreviousInList,
        Act::Quit,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Act::PlayPause => "Play / pause",
            Act::BackSmall => "Back 1 s",
            Act::ForwardSmall => "Forward 1 s",
            Act::Back => "Back 5 s",
            Act::Forward => "Forward 5 s",
            Act::BackLarge => "Back 30 s",
            Act::ForwardLarge => "Forward 30 s",
            Act::StepBack => "Frame back",
            Act::StepForward => "Frame forward",
            Act::GoToStart => "Go to the start",
            Act::PreviousChapter => "Previous chapter",
            Act::NextChapter => "Next chapter",
            Act::Slower => "Slower",
            Act::Faster => "Faster",
            Act::NormalSpeed => "Normal speed",
            Act::VolumeUp => "Volume up",
            Act::VolumeDown => "Volume down",
            Act::Mute => "Mute",
            Act::AudioEarlier => "Sound 10 ms earlier",
            Act::AudioLater => "Sound 10 ms later",
            Act::Night => "Night mode",
            Act::NextAudio => "Next audio track",
            Act::NextSubtitles => "Next subtitles",
            Act::SubtitlesEarlier => "Subtitles 0.1 s earlier",
            Act::SubtitlesLater => "Subtitles 0.1 s later",
            Act::Fullscreen => "Full screen",
            Act::LeaveFullscreen => "Leave full screen",
            Act::Panel => "Show / hide the panel",
            Act::Vsr => "Enhancement on / off",
            Act::Compare => "Before / after wipe",
            Act::HoldOriginal => "Original while held",
            Act::Open => "Open a file",
            Act::Screenshot => "Screenshot",
            Act::Export => "Export the video",
            Act::MarkIn => "Export from here",
            Act::MarkOut => "Export to here",
            Act::ZoomIn => "Zoom in",
            Act::ZoomOut => "Zoom out",
            Act::ZoomReset => "Fit (no zoom or pan)",
            Act::PanLeft => "Pan left",
            Act::PanRight => "Pan right",
            Act::PanUp => "Pan up",
            Act::PanDown => "Pan down",
            Act::NextAspect => "Next aspect ratio",
            Act::AutoCrop => "Black bars cropped on / off",
            Act::Crop => "Crop to a part of the picture / uncrop",
            Act::Playlist => "Show / hide the playlist",
            Act::Loop => "Loop: play the video (or the playlist) again and again",
            Act::NextInList => "Next in the playlist",
            Act::PreviousInList => "Previous in the playlist",
            Act::Quit => "Quit",
        }
    }
}

/// A key with its modifiers, written as "Ctrl+Shift+Right", "Num+", "Space", "A".
pub type Chord = String;

/// Which set of keys to start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KeyPreset {
    #[default]
    Sharpsight,
    /// MPC-HC's defaults, for the keys both have.
    MpcHc,
}

impl KeyPreset {
    pub fn label(self) -> &'static str {
        match self {
            KeyPreset::Sharpsight => "Sharpsight",
            KeyPreset::MpcHc => "MPC-HC",
        }
    }

    fn keys(self) -> &'static [(&'static str, Act)] {
        match self {
            KeyPreset::Sharpsight => SHARPSIGHT,
            KeyPreset::MpcHc => MPC_HC,
        }
    }
}

const SHARPSIGHT: &[(&str, Act)] = &[
    ("Space", Act::PlayPause),
    ("Shift+Left", Act::BackSmall),
    ("Shift+Right", Act::ForwardSmall),
    ("Left", Act::Back),
    ("Right", Act::Forward),
    ("Ctrl+Left", Act::BackLarge),
    ("Ctrl+Right", Act::ForwardLarge),
    (",", Act::StepBack),
    (".", Act::StepForward),
    ("Home", Act::GoToStart),
    ("PageUp", Act::PreviousChapter),
    ("PageDown", Act::NextChapter),
    ("[", Act::Slower),
    ("]", Act::Faster),
    ("Backspace", Act::NormalSpeed),
    ("Up", Act::VolumeUp),
    ("Down", Act::VolumeDown),
    ("M", Act::Mute),
    ("Num-", Act::AudioEarlier),
    ("Num+", Act::AudioLater),
    ("N", Act::Night),
    ("A", Act::NextAudio),
    ("S", Act::NextSubtitles),
    ("Z", Act::SubtitlesEarlier),
    ("X", Act::SubtitlesLater),
    ("F", Act::Fullscreen),
    ("F11", Act::Fullscreen),
    ("Escape", Act::LeaveFullscreen),
    ("Tab", Act::Panel),
    ("E", Act::Vsr),
    ("C", Act::Compare),
    ("O", Act::HoldOriginal),
    ("Ctrl+O", Act::Open),
    ("Ctrl+S", Act::Screenshot),
    ("Ctrl+E", Act::Export),
    ("I", Act::MarkIn),
    ("Shift+O", Act::MarkOut),
    ("Ctrl+=", Act::ZoomIn),
    ("Ctrl+-", Act::ZoomOut),
    ("Ctrl+0", Act::ZoomReset),
    ("Num9", Act::ZoomIn),
    ("Num1", Act::ZoomOut),
    ("Num5", Act::ZoomReset),
    ("Num4", Act::PanLeft),
    ("Num6", Act::PanRight),
    ("Num8", Act::PanUp),
    ("Num2", Act::PanDown),
    ("R", Act::NextAspect),
    ("K", Act::AutoCrop),
    ("Shift+C", Act::Crop),
    ("L", Act::Playlist),
    ("Ctrl+L", Act::Loop),
    ("Ctrl+PageDown", Act::NextInList),
    ("Ctrl+PageUp", Act::PreviousInList),
];

/// MPC-HC's default keys, where it has the same thing (and Sharpsight's own for what it
/// hasn't, where they don't clash).
const MPC_HC: &[(&str, Act)] = &[
    ("Space", Act::PlayPause),
    ("Left", Act::Back),
    ("Right", Act::Forward),
    ("Ctrl+Left", Act::StepBack),
    ("Ctrl+Right", Act::StepForward),
    ("Home", Act::GoToStart),
    ("PageUp", Act::PreviousChapter),
    ("PageDown", Act::NextChapter),
    ("Ctrl+Down", Act::Slower),
    ("Ctrl+Up", Act::Faster),
    ("Ctrl+R", Act::NormalSpeed),
    ("Up", Act::VolumeUp),
    ("Down", Act::VolumeDown),
    ("Ctrl+M", Act::Mute),
    ("Num-", Act::AudioEarlier),
    ("Num+", Act::AudioLater),
    ("A", Act::NextAudio),
    ("S", Act::NextSubtitles),
    ("F1", Act::SubtitlesEarlier),
    ("F2", Act::SubtitlesLater),
    ("Alt+Enter", Act::Fullscreen),
    ("F11", Act::Fullscreen),
    ("Escape", Act::LeaveFullscreen),
    ("Tab", Act::Panel),
    ("E", Act::Vsr),
    ("C", Act::Compare),
    ("Ctrl+O", Act::Open),
    ("Alt+I", Act::Screenshot),
    ("Ctrl+E", Act::Export),
    ("I", Act::MarkIn),
    ("Shift+O", Act::MarkOut),
    ("Num9", Act::ZoomIn),
    ("Num1", Act::ZoomOut),
    ("Num5", Act::ZoomReset),
    ("Num4", Act::PanLeft),
    ("Num6", Act::PanRight),
    ("Num8", Act::PanUp),
    ("Num2", Act::PanDown),
    ("Shift+C", Act::Crop),
    ("L", Act::Playlist),
    ("Ctrl+L", Act::Loop),
    ("Ctrl+PageDown", Act::NextInList),
    ("Ctrl+PageUp", Act::PreviousInList),
    ("Alt+X", Act::Quit),
];

/// The keys, as saved: a preset, and changes to it.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Shortcuts {
    pub preset: KeyPreset,
    /// Keys given another job (None: nothing), over the preset's.
    pub changes: Vec<(Chord, Option<Act>)>,
}

impl Shortcuts {
    /// Every key and what it does.
    pub fn map(&self) -> HashMap<Chord, Act> {
        let mut m: HashMap<Chord, Act> = self.preset.keys().iter().map(|(k, a)| (k.to_string(), *a)).collect();
        for (k, a) in &self.changes {
            match a {
                Some(a) => m.insert(k.clone(), *a),
                None => m.remove(k),
            };
        }
        m
    }

    /// The keys doing `act`, sorted.
    pub fn keys_for(&self, act: Act) -> Vec<Chord> {
        let mut v: Vec<Chord> = self.map().into_iter().filter(|(_, a)| *a == act).map(|(k, _)| k).collect();
        v.sort();
        v
    }

    /// Makes `chord` do `act` (None: nothing).
    pub fn set(&mut self, chord: &str, act: Option<Act>) {
        self.changes.retain(|(k, _)| k != chord);
        let preset = self.preset.keys().iter().find(|(k, _)| *k == chord).map(|(_, a)| *a);
        if preset != act {
            self.changes.push((chord.to_string(), act));
        }
    }

    /// The first key for `act`, for hover texts: " (Space)", or "".
    pub fn hint(&self, act: Act) -> String {
        self.keys_for(act).first().map_or(String::new(), |k| format!(" ({k})"))
    }
}

/// Modifiers held.
#[derive(Debug, Clone, Copy, Default)]
pub struct Mods {
    pub ctrl: bool,
    pub shift: bool,
    pub alt: bool,
}

/// The chord a key press makes, if it's one a shortcut can be (not a modifier alone).
pub fn chord(e: &KeyEvent, m: Mods) -> Option<Chord> {
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    let key = {
        use winit::platform::modifier_supplement::KeyEventExtModifierSupplement;
        e.key_without_modifiers()
    };
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    let key = e.logical_key.clone();
    let numpad = e.location == KeyLocation::Numpad;
    let name = key_name(&key, numpad)?;
    Some(with_mods(&name, m))
}

fn with_mods(name: &str, m: Mods) -> Chord {
    let mut s = String::new();
    if m.ctrl {
        s.push_str("Ctrl+");
    }
    if m.alt {
        s.push_str("Alt+");
    }
    if m.shift {
        s.push_str("Shift+");
    }
    s.push_str(name);
    s
}

fn key_name(key: &Key, numpad: bool) -> Option<String> {
    let named = |n: &NamedKey| -> Option<&'static str> {
        Some(match n {
            // The keypad with Num Lock off.
            NamedKey::ArrowLeft if numpad => "Num4",
            NamedKey::ArrowRight if numpad => "Num6",
            NamedKey::ArrowUp if numpad => "Num8",
            NamedKey::ArrowDown if numpad => "Num2",
            NamedKey::Home if numpad => "Num7",
            NamedKey::End if numpad => "Num1",
            NamedKey::PageUp if numpad => "Num9",
            NamedKey::PageDown if numpad => "Num3",
            NamedKey::Clear if numpad => "Num5",
            NamedKey::Insert if numpad => "Num0",
            NamedKey::Delete if numpad => "Num.",
            NamedKey::Enter if numpad => "NumEnter",
            NamedKey::Space => "Space",
            NamedKey::ArrowLeft => "Left",
            NamedKey::ArrowRight => "Right",
            NamedKey::ArrowUp => "Up",
            NamedKey::ArrowDown => "Down",
            NamedKey::Home => "Home",
            NamedKey::End => "End",
            NamedKey::PageUp => "PageUp",
            NamedKey::PageDown => "PageDown",
            NamedKey::Insert => "Insert",
            NamedKey::Delete => "Delete",
            NamedKey::Backspace => "Backspace",
            NamedKey::Enter => "Enter",
            NamedKey::Escape => "Escape",
            NamedKey::Tab => "Tab",
            NamedKey::F1 => "F1",
            NamedKey::F2 => "F2",
            NamedKey::F3 => "F3",
            NamedKey::F4 => "F4",
            NamedKey::F5 => "F5",
            NamedKey::F6 => "F6",
            NamedKey::F7 => "F7",
            NamedKey::F8 => "F8",
            NamedKey::F9 => "F9",
            NamedKey::F10 => "F10",
            NamedKey::F11 => "F11",
            NamedKey::F12 => "F12",
            NamedKey::MediaPlayPause => "PlayPause",
            NamedKey::MediaTrackNext => "NextTrack",
            NamedKey::MediaTrackPrevious => "PreviousTrack",
            NamedKey::AudioVolumeUp => "VolumeUp",
            NamedKey::AudioVolumeDown => "VolumeDown",
            NamedKey::AudioVolumeMute => "VolumeMute",
            _ => return None,
        })
    };
    match key {
        Key::Named(n) => named(n).map(str::to_string),
        Key::Character(c) => {
            let c = c.to_uppercase();
            Some(if numpad { format!("Num{c}") } else { c })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_have_each_key_once() {
        for p in [KeyPreset::Sharpsight, KeyPreset::MpcHc] {
            let mut seen = std::collections::HashSet::new();
            for (k, _) in p.keys() {
                assert!(seen.insert(*k), "{k} twice in {p:?}");
            }
        }
    }

    #[test]
    fn changes_go_over_the_preset() {
        let mut s = Shortcuts { preset: KeyPreset::MpcHc, ..Default::default() };
        assert_eq!(s.map().get("Ctrl+Right"), Some(&Act::StepForward));
        s.set("Ctrl+Right", Some(Act::ForwardLarge));
        s.set("Space", None);
        let m = s.map();
        assert_eq!(m.get("Ctrl+Right"), Some(&Act::ForwardLarge));
        assert_eq!(m.get("Space"), None);
        // Set back as the preset has it: no change kept.
        s.set("Space", Some(Act::PlayPause));
        assert_eq!(s.changes.len(), 1);
        assert_eq!(s.keys_for(Act::PlayPause), ["Space"]);
    }

    #[test]
    fn names() {
        assert_eq!(key_name(&Key::Character("+".into()), true).as_deref(), Some("Num+"));
        assert_eq!(key_name(&Key::Named(NamedKey::ArrowLeft), true).as_deref(), Some("Num4"));
        assert_eq!(key_name(&Key::Character("a".into()), false).as_deref(), Some("A"));
        assert_eq!(with_mods("Right", Mods { ctrl: true, shift: true, alt: false }), "Ctrl+Shift+Right");
    }
}
