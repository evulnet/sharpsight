//! The controls: the bar along the bottom (play, seek, time) and the Enhance panel (how the
//! video's being decoded, what's done to it, how long it takes, and every setting).

use egui::{Color32, RichText, Ui};
use sharpsight_vfx::Level;

use crate::engine::FrameInfo;
use crate::settings::{
    ASPECTS, Enhance, Family, FrameGenTarget, OutputSize, RestoreKind, SPEEDS, Settings, Supersample, Upscaler, ZOOM,
    builtin_presets, delay_label, speed_label,
};
use crate::shortcuts::{Act, KeyPreset};
use crate::shot::ShotKind;
use crate::source::{DecodePath, VideoInfo};
use crate::stats::{Summary, Timing};
use crate::tracks::{SubMode, Tracks};

pub const GREEN: Color32 = Color32::from_rgb(90, 200, 110);
pub const AMBER: Color32 = Color32::from_rgb(240, 170, 40);
pub const RED: Color32 = Color32::from_rgb(235, 90, 80);

/// What the user asked for this frame.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    TogglePlay,
    Seek(f64),
    Open,
    Fullscreen,
    ResetCounts,
    SetupVsr,
    /// Play this audio track (an index into the tracks; None: none).
    Audio(Option<usize>),
    Subtitles(Option<usize>),
    /// Second subtitles, at the top.
    SecondSubtitles(Option<usize>),
    /// What a key would do.
    Act(Act),
    OpenPath(std::path::PathBuf),
    ForgetPositions,
    /// Offer Sharpsight for video files (Windows), and open Settings to choose it.
    Register,
    Unregister,
    /// Windows' Settings, to choose the default player (the Store's package offers it).
    DefaultApps,
    /// Don't mention this release again.
    SkipUpdate(String),
    /// Switch to this profile.
    Profile(String),
    /// A new profile with this name, from the settings in use.
    NewProfile(String),
    /// The profile in use renamed.
    RenameProfile(String),
    /// The profile in use deleted.
    DeleteProfile,
    SaveProfile,
    RevertProfile,
    /// The source type for the open video, over the profile's Auto (None: back to Auto).
    SourceType(Option<Family>),
    /// Play the playlist's entry: on through the list after it, or just it.
    PlayEntry(usize, bool),
    /// Add videos, a folder, or the open video, to the playlist.
    AddToList,
    AddFolderToList,
    AddOpenToList,
    /// Replace the playlist with a playlist file's, or save it as one.
    OpenList,
    SaveList,
    ClearList,
    RemoveEntry(usize),
    /// Entry moved to before the one at the second index (the length for the end).
    MoveEntry(usize, usize),
    /// Export the open video (its marked part, if marked), or every video in the playlist.
    ExportThis,
    ExportList,
    /// The marked part's ends (None: the start, or the end).
    SetMarks(Option<f64>, Option<f64>),
    CancelExport(usize),
    RemoveExport(usize),
    RetryExport(usize),
    ClearExports,
    ChooseExportFolder,
    ChooseShotFolder,
    /// Show a folder (and, on Windows, the file in it).
    OpenFolder(std::path::PathBuf, Option<std::path::PathBuf>),
}

/// The Export section's: the marked part, and the queue.
#[derive(Default)]
pub struct ExportView {
    pub marks: (Option<f64>, Option<f64>),
    pub rows: Vec<crate::export::Row>,
    /// The open video's HDR (so keeping HDR means something).
    pub hdr: bool,
    pub list_len: usize,
    /// Encoders the GPU has (H.264, HEVC, AV1).
    pub codecs: Vec<crate::export::Codec>,
}

/// A crop of the user's choosing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CropView {
    None,
    Choosing,
    Cropped,
}

/// The open video's source type, when the profile leaves it to Auto.
#[derive(Debug, Clone)]
pub struct SourceView {
    /// Chosen by hand for this video.
    pub chosen: Option<Family>,
    /// What Auto makes of it, and why.
    pub guess: (Family, String),
}

/// What the panel shows that isn't a setting.
pub struct View<'a> {
    /// The playlist's entry playing, and whether the list's being played through.
    pub list_current: Option<usize>,
    pub list_playing: bool,
    /// A crop of the user's: being chosen, or chosen.
    pub crop: CropView,
    pub video: Option<&'a VideoInfo>,
    /// The size the video's made for (as the file's picture is, not turned), once it's
    /// placed.
    pub target: Option<(u32, u32)>,
    pub frame: Option<&'a FrameInfo>,
    pub summary: &'a Summary,
    pub dropped: u64,
    pub late: u64,
    /// The GPU's not keeping up: frames are passed over to stay with the sound.
    pub behind: bool,
    pub playing: bool,
    pub position: f64,
    pub error: Option<&'a str>,
    /// Why there's no NVIDIA GPU to play on, if there isn't.
    pub no_gpu: Option<&'a str>,
    /// Setup's progress, while NVIDIA's SDK downloads.
    pub setup: Option<&'a str>,
    /// A newer release, if one's been found.
    pub update: Option<&'a crate::update::Newer>,
    /// Offered for video files (Windows).
    pub registered: bool,
    pub fullscreen: bool,
    pub tracks: Option<&'a Tracks>,
    pub audio_track: Option<usize>,
    pub sub_track: Option<usize>,
    pub sub2_track: Option<usize>,
    /// Why subtitles aren't showing.
    pub subs_error: Option<&'a str>,
    /// How long drawing the subtitles last took, if any are on.
    pub subs_ms: Option<f32>,
    /// There's a sound output (so volume means something).
    pub has_sound: bool,
    /// What's being bitstreamed to a receiver ("Dolby TrueHD").
    pub bitstreaming: Option<&'static str>,
    pub display: DisplayState,
    /// Black bars found (when they're looked for).
    pub bars: Option<crate::crop::Bars>,
    /// The thumbnail for where the pointer's over the seek bar: its time, the texture and
    /// its size in pixels.
    pub thumb: Option<(f64, egui::TextureId, egui::Vec2)>,
    /// The panel's showing (docked, or over the video in full screen).
    pub panel_open: bool,
    pub source: Option<SourceView>,
    pub export: ExportView,
}

/// What the window's display is, as last looked at.
#[derive(Debug, Clone, Copy, Default)]
pub struct DisplayState {
    /// In HDR mode (None: the system doesn't say).
    pub hdr_mode: Option<bool>,
    /// The window can be drawn in HDR.
    pub capable: bool,
    /// As it reports them, nits.
    pub peak: Option<f32>,
    pub sdr_white: Option<f32>,
    /// Drawing in HDR now.
    pub drawing_hdr: bool,
}

/// State the panel keeps between frames.
#[derive(Default)]
pub struct PanelState {
    /// The playlist's entry being dragged to another place.
    list_drag: Option<usize>,
    /// The seek bar's position while it's dragged.
    drag: Option<f64>,
    last_drag_seek: Option<std::time::Instant>,
    /// A profile's name being typed: for a new one, or (`renaming`) the one in use.
    profile_name: Option<String>,
    renaming: bool,
    /// A profile picked with changes to the one in use not saved: asking about them.
    switching: Option<String>,
    /// Asking whether to delete the profile in use.
    deleting: bool,
    /// The language fields as typed, until they're left.
    audio_langs: Option<String>,
    sub_langs: Option<String>,
    /// Waiting for a key to give this job to.
    pub capture: Option<Act>,
    /// The time under the pointer on the seek bar, as last drawn.
    pub hover_at: Option<f64>,
    /// The controls' widths as last drawn (with what's around them), for fitting them in.
    widths: [Option<f32>; ITEMS],
}

/// On a Mac: no NVIDIA SDK (RTX Video, RTX HDR, NVIDIA frame generation) and no export
/// (NVIDIA's encoder), so their controls aren't shown.
const MAC: bool = cfg!(target_os = "macos");

pub fn time(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
    } else {
        format!("{}:{:02}", s / 60, s % 60)
    }
}

/// Play or pause, drawn (the fonts have no such symbols).
fn play_button(ui: &mut Ui, enabled: bool, playing: bool) -> egui::Response {
    let r = ui.add_enabled(enabled, egui::Button::new("").min_size(egui::vec2(30.0, 24.0)));
    let colour = ui.style().interact(&r).fg_stroke.color;
    let c = r.rect.center();
    let p = ui.painter();
    if playing {
        for dx in [-3.5f32, 3.5] {
            p.rect_filled(egui::Rect::from_center_size(c + egui::vec2(dx, 0.0), egui::vec2(3.5, 12.0)), 1.0, colour);
        }
    } else {
        p.add(egui::Shape::convex_polygon(
            vec![c + egui::vec2(-4.5, -6.5), c + egui::vec2(6.5, 0.0), c + egui::vec2(-4.5, 6.5)],
            colour,
            egui::Stroke::NONE,
        ));
    }
    r
}

/// The playlist's small drawn icons.
#[derive(Clone, Copy)]
enum Icon {
    Handle,
    Play,
    Remove,
}

fn icon(ui: &mut Ui, icon: Icon) -> egui::Response {
    let (sense, size) = match icon {
        Icon::Handle => (egui::Sense::drag(), egui::vec2(14.0, 18.0)),
        _ => (egui::Sense::click(), egui::vec2(18.0, 18.0)),
    };
    let (rect, r) = ui.allocate_exact_size(size, sense);
    let style = ui.style().interact(&r);
    if !matches!(icon, Icon::Handle) && (r.hovered() || r.has_focus()) {
        ui.painter().rect_filled(rect, 3.0, style.bg_fill);
    }
    let (colour, c, p) = (style.fg_stroke.color, rect.center(), ui.painter());
    match icon {
        Icon::Handle => {
            for dy in [-4.0f32, 0.0, 4.0] {
                p.hline(c.x - 4.5..=c.x + 4.5, c.y + dy, egui::Stroke::new(1.5, colour));
            }
        }
        Icon::Play => {
            p.add(egui::Shape::convex_polygon(
                vec![c + egui::vec2(-3.5, -5.0), c + egui::vec2(5.0, 0.0), c + egui::vec2(-3.5, 5.0)],
                colour,
                egui::Stroke::NONE,
            ));
        }
        Icon::Remove => {
            let k = egui::Stroke::new(1.5, colour);
            p.line_segment([c + egui::vec2(-4.0, -4.0), c + egui::vec2(4.0, 4.0)], k);
            p.line_segment([c + egui::vec2(-4.0, 4.0), c + egui::vec2(4.0, -4.0)], k);
        }
    }
    r
}

/// The bar along the bottom.
/// What's on the controls' row, right to left (as it's laid out), but for the play button
/// and the time, on the left.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Item {
    Fullscreen,
    Panel,
    Loop,
    Playlist,
    Recent,
    Open,
    Vsr,
    Tracks,
    Volume,
    Sound,
    Speed,
    More,
    Play,
    Time,
}

const ITEMS: usize = 14;

/// The items on the row, right to left.
const ROW: [Item; 11] = [
    Item::Fullscreen,
    Item::Panel,
    Item::Loop,
    Item::Playlist,
    Item::Recent,
    Item::Open,
    Item::Vsr,
    Item::Tracks,
    Item::Volume,
    Item::Sound,
    Item::Speed,
];

/// What goes in the More menu, a step at a time as the window narrows: the least used
/// first. Play, the time, Sound, full screen and More itself always stay.
const FOLDS: [&[Item]; 4] = [
    &[Item::Recent, Item::Playlist, Item::Loop, Item::Open],
    &[Item::Tracks, Item::Volume],
    &[Item::Vsr, Item::Panel],
    &[Item::Speed],
];

/// The least the seek bar's given beside the buttons before it goes on a row of its own.
const LEAST_SEEK: f32 = 250.0;

/// How the controls fit the width they have.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fit {
    /// The seek bar on a row of its own, above the buttons.
    two_rows: bool,
    /// How many of [`FOLDS`] are in the More menu.
    folded: usize,
}

impl Fit {
    fn shows(&self, item: Item) -> bool {
        !FOLDS[..self.folded].iter().any(|f| f.contains(&item))
    }
}

/// The fit for `width`, given each item's width (`w`, with what's around it).
fn fit(width: f32, w: impl Fn(Item) -> f32) -> Fit {
    let row = |folded: usize| {
        let fit = Fit { two_rows: false, folded };
        let more = if folded > 0 { w(Item::More) } else { 0.0 };
        ROW.iter().filter(|&&i| fit.shows(i)).map(|&i| w(i)).sum::<f32>() + more
    };
    if w(Item::Play) + w(Item::Time) + row(0) + LEAST_SEEK <= width {
        return Fit { two_rows: false, folded: 0 };
    }
    let folded = (0..=FOLDS.len()).find(|&f| w(Item::Play) + row(f) <= width).unwrap_or(FOLDS.len());
    Fit { two_rows: true, folded }
}

pub fn controls(ui: &mut Ui, v: &View, s: &mut Settings, st: &mut PanelState, actions: &mut Vec<Action>) {
    let known = v.video.and_then(|i| i.duration);
    let shown = st.drag.unwrap_or(v.position);
    // Each item's width as last drawn, or a guess from its label till it's been drawn.
    let spacing = ui.spacing().item_spacing.x;
    let pad = ui.spacing().button_padding.x * 2.0 + spacing;
    let text = |ui: &Ui, t: &str| {
        ui.fonts_mut(|f| f.layout_no_wrap(t.into(), egui::TextStyle::Button.resolve(ui.style()), egui::Color32::WHITE))
            .size()
            .x
    };
    let guess = |ui: &Ui, i: Item| -> f32 {
        match i {
            Item::Fullscreen => text(ui, "Exit full screen") + pad,
            Item::Panel => text(ui, "Panel") + pad,
            Item::Loop => text(ui, "Loop") + pad,
            Item::Playlist => text(ui, "Playlist") + pad,
            Item::Recent => {
                if s.recent.is_empty() {
                    0.0
                } else {
                    text(ui, "Recent") + pad
                }
            }
            Item::Open => text(ui, "Open…") + pad,
            Item::Vsr => text(ui, "Enhance") + pad + spacing * 2.0,
            Item::Tracks => v.tracks.map_or(0.0, |t| {
                let n = [!t.chapters.is_empty(), !t.subtitles.is_empty(), !t.audio.is_empty()]
                    .iter()
                    .filter(|&&x| x)
                    .count();
                n as f32 * (text(ui, "Subtitles") + pad)
            }),
            Item::Volume => 80.0 + spacing,
            Item::Sound => text(ui, "Muted") + pad,
            Item::Speed => text(ui, "0.25x") + pad + spacing * 2.0,
            Item::More => text(ui, "More") + pad,
            Item::Play => 30.0 + spacing,
            Item::Time => text(ui, "0:00:00 / 0:00:00") + spacing,
        }
    };
    let widths: [f32; ITEMS] = std::array::from_fn(|k| st.widths[k].unwrap_or_else(|| guess(ui, ALL[k])));
    let f = fit(ui.available_width(), |i| widths[i as usize]);
    // Remembered so the layout keeps to the width it was worked out for.
    let measure = |ui: &mut Ui, st: &mut PanelState, i: Item, draw: &mut dyn FnMut(&mut Ui)| {
        let before = ui.available_width();
        draw(ui);
        st.widths[i as usize] = Some(before - ui.available_width());
    };

    let buttons = |ui: &mut Ui, st: &mut PanelState, s: &mut Settings, actions: &mut Vec<Action>| {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for item in ROW.iter().copied() {
                // More, left of Panel and full screen.
                if item == Item::Loop && f.folded > 0 {
                    measure(ui, st, Item::More, &mut |ui| {
                        ui.menu_button("More", |ui| {
                            for fold in &FOLDS[..f.folded] {
                                for &i in fold.iter() {
                                    draw_item(ui, i, v, s, actions);
                                }
                            }
                        })
                        .response
                        .on_hover_text("The controls there's no room for here");
                    });
                }
                if f.shows(item) {
                    measure(ui, st, item, &mut |ui| draw_item(ui, item, v, s, actions));
                }
            }
            if !f.two_rows {
                let width = ui.available_width();
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    seek_bar(ui, v, st, actions, width - 16.0);
                });
            }
        });
    };

    if f.two_rows {
        ui.horizontal(|ui| {
            ui.label(RichText::new(time(shown)).monospace());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(known.map_or(String::new(), time)).monospace());
                let width = ui.available_width();
                ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                    seek_bar(ui, v, st, actions, width - 16.0);
                });
            });
        });
    }
    ui.horizontal(|ui| {
        measure(ui, st, Item::Play, &mut |ui| {
            if play_button(ui, v.video.is_some(), v.playing).on_hover_text("Play / pause (Space)").clicked() {
                actions.push(Action::TogglePlay);
            }
        });
        if !f.two_rows {
            let text = match known {
                Some(d) => format!("{} / {}", time(shown), time(d)),
                None => time(shown),
            };
            measure(ui, st, Item::Time, &mut |ui| {
                ui.label(RichText::new(text.clone()).monospace());
            });
        }
        buttons(ui, st, s, actions);
    });
}

const ALL: [Item; ITEMS] = [
    Item::Fullscreen,
    Item::Panel,
    Item::Loop,
    Item::Playlist,
    Item::Recent,
    Item::Open,
    Item::Vsr,
    Item::Tracks,
    Item::Volume,
    Item::Sound,
    Item::Speed,
    Item::More,
    Item::Play,
    Item::Time,
];

/// One of the controls, on the row or in the More menu (where a click closes it).
fn draw_item(ui: &mut Ui, item: Item, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    let mut clicked = false;
    match item {
        Item::Fullscreen => {
            if ui
                .button(if v.fullscreen { "Exit full screen" } else { "Full screen" })
                .on_hover_text("F or double-click")
                .clicked()
            {
                actions.push(Action::Fullscreen);
                clicked = true;
            }
        }
        Item::Panel => {
            if ui
                .selectable_label(v.panel_open, "Panel")
                .on_hover_text(if v.fullscreen {
                    "The panel, over the video (Tab); it also comes out at the screen's right edge"
                } else {
                    "Show or hide the panel (Tab)"
                })
                .clicked()
            {
                actions.push(Action::Act(Act::Panel));
                clicked = true;
            }
        }
        Item::Loop => {
            if ui
                .selectable_label(s.repeat, "Loop")
                .on_hover_text(format!(
                    "Play the video again from the start when it ends (the whole list, playing a playlist){}",
                    s.shortcuts.hint(Act::Loop)
                ))
                .clicked()
            {
                actions.push(Action::Act(Act::Loop));
                clicked = true;
            }
        }
        Item::Playlist => {
            if ui
                .selectable_label(s.show_playlist && !v.fullscreen, "Playlist")
                .on_hover_text(format!("Show or hide the playlist{}", s.shortcuts.hint(Act::Playlist)))
                .clicked()
            {
                actions.push(Action::Act(Act::Playlist));
                clicked = true;
            }
        }
        Item::Recent => {
            if !s.recent.is_empty() {
                ui.menu_button("Recent", |ui| {
                    for p in &s.recent {
                        let path = std::path::Path::new(p);
                        let name = path.file_name().map_or(p.clone(), |n| n.to_string_lossy().into_owned());
                        if ui.button(name).on_hover_text(p).clicked() {
                            actions.push(Action::OpenPath(path.to_path_buf()));
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Clear the list").clicked() {
                        s.recent.clear();
                        ui.close();
                    }
                })
                .response
                .on_hover_text("Files opened lately");
            }
        }
        Item::Open => {
            if ui
                .button("Open…")
                .on_hover_text(format!("Open a video{}, or drop a file on the window", s.shortcuts.hint(Act::Open)))
                .clicked()
            {
                actions.push(Action::Open);
                clicked = true;
            }
        }
        Item::Vsr => {
            let mut on = s.enhance.enabled;
            if ui.toggle_value(&mut on, "Enhance").on_hover_text("Turn enhancement on or off (E)").changed() {
                s.enhance.enabled = on;
            }
            if ui.layout().main_dir() == egui::Direction::RightToLeft {
                ui.separator();
            }
        }
        Item::Tracks => {
            if let Some(t) = v.tracks {
                track_menus(ui, v, t, actions);
            }
        }
        Item::Volume => {
            ui.add_enabled_ui(v.has_sound, |ui| {
                ui.spacing_mut().slider_width = 80.0;
                let pct = (s.volume * 100.0).round() as u32;
                ui.add(egui::Slider::new(&mut s.volume, 0.0..=2.0).show_value(false))
                    .on_hover_text(format!("Volume {pct}% (Up / Down; above 100% boosts)"));
            });
        }
        Item::Sound => {
            ui.add_enabled_ui(v.has_sound, |ui| {
                let label = if s.muted { "Muted" } else { "Sound" };
                ui.toggle_value(&mut s.muted, label).on_hover_text("Mute (M)");
            });
        }
        Item::Speed => {
            speed_menu(ui, s);
            if ui.layout().main_dir() == egui::Direction::RightToLeft {
                ui.separator();
            }
        }
        Item::More | Item::Play | Item::Time => {}
    }
    if clicked {
        ui.close();
    }
}

/// The seek bar, `width` wide.
fn seek_bar(ui: &mut Ui, v: &View, st: &mut PanelState, actions: &mut Vec<Action>, width: f32) {
    let known = v.video.and_then(|i| i.duration);
    let duration = known.unwrap_or(0.0);
    let shown = st.drag.unwrap_or(v.position);
    ui.spacing_mut().slider_width = width.max(40.0);
    let mut pos = if known.is_some() { shown } else { 0.0 };
    let r = ui.add_enabled(
        duration > 0.0,
        egui::Slider::new(&mut pos, 0.0..=duration.max(0.001)).show_value(false).trailing_fill(true),
    );
    if duration > 0.0 {
        if let Some(t) = v.tracks {
            chapter_ticks(ui, &r, t, duration);
        }
        marks(ui, &r, v.export.marks, duration);
        st.hover_at = seek_tip(ui, &r, v, duration);
    } else {
        st.hover_at = None;
    }
    if r.dragged() || r.changed() {
        st.drag = Some(pos);
        let now = std::time::Instant::now();
        // Seek as it's dragged, but not more than a few times a second.
        if st.last_drag_seek.is_none_or(|t| now.duration_since(t).as_millis() > 150) {
            st.last_drag_seek = Some(now);
            actions.push(Action::Seek(pos));
        }
    }
    if r.drag_stopped() || (r.changed() && !r.dragged()) {
        actions.push(Action::Seek(pos));
        st.drag = None;
        st.last_drag_seek = None;
    }
}

/// The Audio, Subtitles and Chapters menus (those the file has).
fn track_menus(ui: &mut Ui, v: &View, t: &Tracks, actions: &mut Vec<Action>) {
    // Right to left: so chapters, subtitles, audio read left to right.
    if !t.chapters.is_empty() {
        ui.menu_button("Chapters", |ui| {
            let current = t.chapter_at(v.position);
            for (i, c) in t.chapters.iter().enumerate() {
                let text = format!("{}  {}", time(c.start), c.title);
                if ui.selectable_label(current == Some(i), text).clicked() {
                    actions.push(Action::Seek(c.start));
                    ui.close();
                }
            }
        })
        .response
        .on_hover_text("Page Up / Page Down for the previous / next");
    }
    if !t.subtitles.is_empty() {
        ui.menu_button("Subtitles", |ui| {
            if ui.selectable_label(v.sub_track.is_none(), "None").clicked() {
                actions.push(Action::Subtitles(None));
                ui.close();
            }
            for (i, tr) in t.subtitles.iter().enumerate() {
                if ui.selectable_label(v.sub_track == Some(i), &tr.label).clicked() {
                    actions.push(Action::Subtitles(Some(i)));
                    ui.close();
                }
            }
        })
        .response
        .on_hover_text("S for the next");
    }
    if t.audio.len() > 1 || (t.audio.len() == 1 && v.audio_track.is_none()) {
        ui.menu_button("Audio", |ui| {
            for (i, tr) in t.audio.iter().enumerate() {
                if ui.selectable_label(v.audio_track == Some(i), &tr.label).clicked() {
                    actions.push(Action::Audio(Some(i)));
                    ui.close();
                }
            }
            if ui.selectable_label(v.audio_track.is_none(), "None").clicked() {
                actions.push(Action::Audio(None));
                ui.close();
            }
        })
        .response
        .on_hover_text("A for the next");
    }
}

/// The speed, as a menu of speeds.
fn speed_menu(ui: &mut Ui, s: &mut Settings) {
    let text = RichText::new(speed_label(s.speed));
    let text = if s.speed != 1.0 { text.color(AMBER).strong() } else { text };
    ui.menu_button(text, |ui| {
        for &v in &SPEEDS {
            if ui.selectable_label((s.speed - v).abs() < 1e-6, speed_label(v)).clicked() {
                s.speed = v;
                ui.close();
            }
        }
    })
    .response
    .on_hover_text(format!(
        "Playback speed, the sound's pitch kept{}{}",
        s.shortcuts.hint(Act::Slower),
        s.shortcuts.hint(Act::Faster)
    ));
}

/// The time under the pointer on the seek bar (and its chapter's name, and a thumbnail
/// when there's one), in a tooltip. Returns the time.
fn seek_tip(ui: &mut Ui, r: &egui::Response, v: &View, duration: f64) -> Option<f64> {
    let p = r.hover_pos()?;
    let rect = r.rect;
    let inset = rect.height() / 2.5;
    let (left, width) = (rect.left() + inset, (rect.width() - 2.0 * inset).max(1.0));
    let at = ((p.x - left) / width).clamp(0.0, 1.0) as f64 * duration;
    let name = v.tracks.and_then(|t| t.chapter_at(at).map(|i| t.chapters[i].title.as_str()));
    let text = match name {
        Some(n) => format!("{}  {n}", time(at)),
        None => time(at),
    };
    egui::Tooltip::always_open(ui.ctx().clone(), ui.layer_id(), r.id.with("seek-tip"), egui::PopupAnchor::Pointer)
        .show(|ui| {
            if let Some((_, tex, size)) = v.thumb {
                // 200 points wide (from 320 pixels, so it's sharp at up to 160% scaling).
                let size = size * (200.0 / size.x.max(1.0));
                ui.image(egui::load::SizedTexture::new(tex, size));
            }
            ui.label(text);
        });
    Some(at)
}

/// Marks on the seek bar where chapters start, with their names on hover.
fn chapter_ticks(ui: &mut Ui, r: &egui::Response, t: &Tracks, duration: f64) {
    let rect = r.rect;
    // The slider's rail is inset by its handle's radius.
    let inset = rect.height() / 2.5;
    let (left, width) = (rect.left() + inset, (rect.width() - 2.0 * inset).max(1.0));
    let colour = ui.visuals().widgets.noninteractive.fg_stroke.color;
    for c in t.chapters.iter().filter(|c| c.start > 0.0 && c.start < duration) {
        let x = left + width * (c.start / duration) as f32;
        ui.painter()
            .line_segment([egui::pos2(x, rect.center().y - 6.0), egui::pos2(x, rect.center().y + 6.0)], (2.0, colour));
    }
}

/// The part marked for exporting, as a band under the seek bar's rail with its ends.
fn marks(ui: &mut Ui, r: &egui::Response, marks: (Option<f64>, Option<f64>), duration: f64) {
    if marks == (None, None) {
        return;
    }
    let rect = r.rect;
    let inset = rect.height() / 2.5;
    let (left, width) = (rect.left() + inset, (rect.width() - 2.0 * inset).max(1.0));
    let x = |t: f64| left + width * (t / duration).clamp(0.0, 1.0) as f32;
    let (a, b) = (x(marks.0.unwrap_or(0.0)), x(marks.1.unwrap_or(duration)));
    let y = rect.center().y + 6.0;
    let colour = Color32::from_rgb(250, 190, 60);
    ui.painter().rect_filled(egui::Rect::from_min_max(egui::pos2(a, y), egui::pos2(b, y + 3.0)), 1.0, colour);
    for (t, at) in [(marks.0, a), (marks.1, b)] {
        if t.is_some() {
            ui.painter().line_segment([egui::pos2(at, rect.center().y - 7.0), egui::pos2(at, y + 3.0)], (2.0, colour));
        }
    }
}

fn badge(ui: &mut Ui, colour: Color32, text: &str) {
    egui::Frame::new()
        .fill(colour.gamma_multiply(0.25))
        .stroke(egui::Stroke::new(1.0, colour))
        .corner_radius(4.0)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(text).color(colour).strong());
        });
}

fn ms(t: Option<Timing>) -> (String, String) {
    match t {
        Some(t) => (format!("{:.2}", t.mean), format!("{:.2}", t.p95)),
        None => ("–".into(), "–".into()),
    }
}

/// A slider over the levels that differ for `family` (two for Streaming). The level is only
/// written when the slider moves, so switching families and back keeps it.
fn level_slider(ui: &mut Ui, level: &mut Level, family: Family) -> egui::Response {
    let levels = family.levels();
    let mut i = family.step(*level);
    let r = ui.add(
        egui::Slider::new(&mut i, 0..=levels.len() - 1)
            .text("Level")
            .custom_formatter(|v, _| levels[v as usize].1.to_string()),
    );
    if r.changed() {
        *level = levels[i].0;
    }
    r
}

/// The Enhance panel.
pub fn enhance(ui: &mut Ui, v: &View, s: &mut Settings, st: &mut PanelState, actions: &mut Vec<Action>) {
    let row = egui::vec2(ui.available_width(), ui.spacing().interact_size.y);
    ui.allocate_ui_with_layout(row, egui::Layout::right_to_left(egui::Align::Center), |ui| {
        if ui.small_button("Hide").on_hover_text("Hide the panel (Tab)").clicked() {
            actions.push(Action::Act(Act::Panel));
        }
    });
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        if let Some(n) = v.update {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("Sharpsight {} is out.", n.version)).color(GREEN));
                ui.hyperlink_to("Download", &n.url);
                if ui.small_button("Not this one").clicked() {
                    actions.push(Action::SkipUpdate(n.version.clone()));
                }
            });
            ui.separator();
        }
        if let Some(e) = v.error {
            ui.colored_label(RED, e);
            ui.separator();
        }
        decoding(ui, v, s);
        ui.separator();
        performance(ui, v, s, actions);
        ui.separator();
        settings(ui, v, s, st, actions);
        ui.separator();
        hdr(ui, v, s);
        ui.separator();
        deinterlace(ui, v, s);
        ui.separator();
        playback(ui, v, s, actions);
        ui.separator();
        picture(ui, v, s, actions);
        ui.separator();
        if !MAC {
            export(ui, v, s, actions);
            ui.separator();
        }
        subtitles(ui, v, s, actions);
        ui.separator();
        languages(ui, s, st);
        ui.separator();
        keys(ui, s, st);
        ui.separator();
        about(ui, v, s, actions);
    });
}

/// The version, update checks, and being offered for video files.
fn about(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    ui.heading("About");
    ui.horizontal(|ui| {
        ui.label(format!("Sharpsight {}", env!("CARGO_PKG_VERSION")));
        ui.hyperlink_to("Releases", crate::update::releases_page());
        ui.hyperlink_to("Source code", env!("CARGO_PKG_REPOSITORY"));
        if ui.small_button("Copy version info").on_hover_text("For a bug report: versions, GPU and system").clicked() {
            ui.ctx().copy_text(version_info());
        }
    });
    ui.label(
        RichText::new(if MAC {
            "Free and open source, under the MIT or Apache 2.0 licence (your choice)."
        } else {
            "Free and open source, under the MIT or Apache 2.0 licence (your choice). NVIDIA's VSR and frame \
                 generation come from NVIDIA's own SDK, downloaded from NVIDIA under its licence."
        })
        .weak(),
    );
    if !cfg!(feature = "store") {
        ui.checkbox(&mut s.check_updates, "Check for a new version once a day")
            .on_hover_text("Asks GitHub for the latest release. Nothing's sent but the request itself.");
    }
    ui.checkbox(&mut s.open_here, "Play videos opened from elsewhere in this window").on_hover_text(
        "A video opened from the file manager (or Open with) while Sharpsight's open plays in the window \
         that's open, rather than a new one.",
    );
    if cfg!(all(windows, feature = "store")) {
        if ui
            .button("Choose as the default player…")
            .on_hover_text("Opens Settings, where Windows lets you make Sharpsight the default for video files.")
            .clicked()
        {
            actions.push(Action::DefaultApps);
        }
    } else if cfg!(windows) {
        ui.horizontal_wrapped(|ui| {
            if ui
                .button(if v.registered { "Choose as the default player…" } else { "Offer for video files…" })
                .on_hover_text(
                    "Puts Sharpsight under \"Open with\" for video files, and opens Settings, where Windows \
                     lets you make it the default.",
                )
                .clicked()
            {
                actions.push(Action::Register);
            }
            if v.registered && ui.small_button("Stop offering").clicked() {
                actions.push(Action::Unregister);
            }
        });
    }
}

/// Versions, the GPU and the system, for a bug report.
fn version_info() -> String {
    let gpu = sharpsight_cuda::Cuda::get().map_or_else(|e| format!("no CUDA ({e})"), |c| c.name.clone());
    format!(
        "Sharpsight {}\nFFmpeg {}\nGPU: {gpu}\nOS: {} {}\n",
        env!("CARGO_PKG_VERSION"),
        sharpsight_media::ffmpeg_version(),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

/// Speed, the sound's timing and night mode, stepping, and picking up where left off.
fn playback(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    ui.heading("Playback");
    ui.horizontal(|ui| {
        ui.label("Speed");
        let r = ui.add(
            egui::Slider::new(&mut s.speed, 0.1..=4.0)
                .logarithmic(true)
                .custom_formatter(|v, _| speed_label(v))
                .custom_parser(|t| t.trim_end_matches(['×', 'x']).trim().parse().ok()),
        );
        r.on_hover_text("The sound keeps its pitch (time-stretched, not sped up like a tape).");
        if s.speed != 1.0 && ui.small_button("1×").clicked() {
            s.speed = 1.0;
        }
    });
    ui.add_enabled_ui(v.has_sound, |ui| {
        ui.horizontal(|ui| {
            ui.label("Sound delay");
            ui.add(
                egui::Slider::new(&mut s.audio_delay, -2.0..=2.0)
                    .step_by(0.01)
                    .custom_formatter(|d, _| format!("{:+.0} ms", d * 1000.0))
                    .custom_parser(|t| t.trim_end_matches("ms").trim().parse::<f64>().ok().map(|ms| ms / 1000.0)),
            )
            .on_hover_text(format!(
                "Positive: the sound's later than the picture; negative: earlier. For this file{}{}",
                s.shortcuts.hint(Act::AudioEarlier),
                s.shortcuts.hint(Act::AudioLater)
            ));
            if s.audio_delay != 0.0 && ui.small_button("0").on_hover_text("No delay").clicked() {
                s.audio_delay = 0.0;
            }
        });
        if s.audio_delay != 0.0 {
            ui.label(RichText::new(delay_label(s.audio_delay)).weak());
        }
        ui.checkbox(&mut s.night, format!("Night mode{}", s.shortcuts.hint(Act::Night)))
            .on_hover_text("Loud parts (explosions) quieter and quiet parts (dialogue) louder, for listening low.");
    });
    if cfg!(windows) {
        ui.checkbox(&mut s.passthrough, "Bitstream Dolby / DTS to a receiver").on_hover_text(
            "Dolby Digital, Dolby Digital Plus, TrueHD (Atmos included) and DTS (DTS-HD and DTS:X included) go \
             to the receiver undecoded, over HDMI or S/PDIF, for it to decode. Sharpsight then has the device \
             to itself, and its volume, night mode and speeds other than 1× don't apply (it decodes at other \
             speeds). What the device won't take is decoded as usual.",
        );
        if let Some(what) = v.bitstreaming {
            ui.label(RichText::new(format!("Bitstreaming {what}")).weak());
        } else if s.passthrough && v.has_sound {
            ui.label(RichText::new("Decoding this track (it can't be bitstreamed here)").weak());
        }
    }
    ui.horizontal(|ui| {
        ui.add_enabled_ui(v.video.is_some(), |ui| {
            if ui.button("Frame back").on_hover_text(format!("Pauses{}", s.shortcuts.hint(Act::StepBack))).clicked() {
                actions.push(Action::Act(Act::StepBack));
            }
            if ui
                .button("Frame forward")
                .on_hover_text(format!("Pauses{}", s.shortcuts.hint(Act::StepForward)))
                .clicked()
            {
                actions.push(Action::Act(Act::StepForward));
            }
        });
    });
    ui.checkbox(&mut s.variable_refresh, "Variable refresh (G-Sync / FreeSync)").on_hover_text(
        "Each frame goes to the display when it's due, rather than at its next refresh: with G-Sync or \
         FreeSync on, the display refreshes then, so 25 fps doesn't judder on a 144 Hz display. Leave \
         off without it (frames would wait for the fixed refresh anyway).",
    );
    ui.checkbox(&mut s.match_refresh, "Match the refresh rate in full screen").on_hover_text(
        "In full screen, the display switches to a rate that fits the video: 23.976 fps films at \
         23.976, 47.952 or 119.88 Hz, and 25 fps at 50 Hz, where the display offers it. Each frame then \
         stays up for the same number of refreshes, so pans don't judder. The screen may go blank for \
         a moment as it switches, and its own rate comes back when full screen ends. Not needed with \
         variable refresh.",
    );
    ui.horizontal(|ui| {
        ui.checkbox(&mut s.resume, "Pick up where I left off")
            .on_hover_text("Each file starts where it was last stopped (unless that was near its start or end).");
        if !s.positions.is_empty()
            && ui.small_button("Forget").on_hover_text(format!("{} files remembered", s.positions.len())).clicked()
        {
            actions.push(Action::ForgetPositions);
        }
    });
}

/// The picture's shape, black bars, zoom and pan, and screenshots.
fn picture(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    ui.heading("Picture");
    let hint = s.shortcuts.hint(Act::Crop);
    let p = &mut s.picture;
    ui.horizontal(|ui| {
        ui.label("Shape");
        let current = ASPECTS.iter().find(|a| a.1 == p.aspect).map_or("custom", |a| a.0);
        egui::ComboBox::from_id_salt("aspect").selected_text(current).show_ui(ui, |ui| {
            for (name, a) in ASPECTS {
                ui.selectable_value(&mut p.aspect, a, name);
            }
        });
        if let Some(v) = v.video {
            ui.label(RichText::new(format!("(the file's {:.3}:1)", v.aspect)).weak());
        }
    });
    ui.checkbox(&mut p.auto_crop, "Cut off black bars").on_hover_text(
        "Letterboxing and pillarboxing are found as it plays (a few seconds' looking) and cut off, so the \
         picture fills more of the window. If the picture's seen where the bars were, they come back at once.",
    );
    ui.horizontal(|ui| match v.crop {
        CropView::Choosing => {
            ui.label("Drag across the picture…");
            if ui.small_button("Cancel").clicked() {
                actions.push(Action::Act(Act::Crop));
            }
        }
        CropView::Cropped => {
            let size = v.frame.filter(|f| f.region.is_some()).map(|f| f.source_size);
            let of = v.video.map(|i| (i.width, i.height));
            if let (Some((w, h)), Some((fw, fh))) = (size, of) {
                ui.label(format!("Cropped to {w} × {h} of {fw} × {fh}"));
            } else {
                ui.label("Cropped");
            }
            if ui.small_button("Uncrop").on_hover_text(format!("The whole picture again{hint}")).clicked() {
                actions.push(Action::Act(Act::Crop));
            }
        }
        CropView::None => {
            if ui
                .add_enabled(v.video.is_some(), egui::Button::new("Crop…"))
                .on_hover_text(format!(
                    "Pauses, for you to drag across the part of the picture to see. Only that part is \
                         enhanced, at the window's size, and the window takes its shape. Drag the picture \
                         to look around it. It's for this video only{hint}."
                ))
                .clicked()
            {
                actions.push(Action::Act(Act::Crop));
            }
        }
    });
    if p.auto_crop {
        let text = match v.bars {
            Some(b) if !b.is_none() => {
                format!("Bars found: {} top, {} bottom, {} left, {} right", b.top, b.bottom, b.left, b.right)
            }
            Some(_) => "No bars found (yet)".to_string(),
            None => "Looking…".to_string(),
        };
        ui.label(RichText::new(text).weak());
    }
    ui.horizontal(|ui| {
        ui.label("Zoom");
        ui.add(
            egui::Slider::new(&mut p.zoom, ZOOM.0..=ZOOM.1)
                .logarithmic(true)
                .custom_formatter(|z, _| format!("{:.0}%", z * 100.0))
                .custom_parser(|t| t.trim_end_matches('%').trim().parse::<f64>().ok().map(|z| z / 100.0)),
        )
        .on_hover_text("Ctrl + mouse wheel too; drag the picture to move it");
        if (p.zoom != 1.0 || p.pan != (0.0, 0.0)) && ui.small_button("Fit").clicked() {
            (p.zoom, p.pan) = (1.0, (0.0, 0.0));
        }
    });
    if p.zoom != 1.0 || p.pan != (0.0, 0.0) {
        ui.horizontal(|ui| {
            ui.label("Move");
            ui.add(egui::Slider::new(&mut p.pan.0, -0.5..=0.5).show_value(false).text("across"));
            ui.add(egui::Slider::new(&mut p.pan.1, -0.5..=0.5).show_value(false).text("down"));
        });
    }
    ui.horizontal(|ui| {
        ui.label("Screenshot of");
        egui::ComboBox::from_id_salt("shot").selected_text(s.shot.label()).show_ui(ui, |ui| {
            for k in ShotKind::ALL {
                ui.selectable_value(&mut s.shot, k, k.label());
            }
        });
        if ui
            .add_enabled(v.video.is_some(), egui::Button::new("Take"))
            .on_hover_text(format!(
                "Saved as PNG at the picture's own resolution, to {}{}. HDR is saved as 16-bit PQ.",
                shot_folder(s).display(),
                s.shortcuts.hint(Act::Screenshot)
            ))
            .clicked()
        {
            actions.push(Action::Act(Act::Screenshot));
        }
    });
    let folder = shot_folder(s);
    if folder_row(ui, "Screenshots go to", &folder, s.shot_folder.is_some(), actions, Action::ChooseShotFolder, || {
        Action::OpenFolder(folder.clone(), None)
    }) {
        s.shot_folder = None;
    }
}

fn shot_folder(s: &Settings) -> std::path::PathBuf {
    s.shot_folder.clone().unwrap_or_else(crate::shot::default_folder)
}

/// "Saved to <folder>", with Change…, Open and (when it's been chosen) Default. True when
/// Default was clicked.
fn folder_row(
    ui: &mut Ui,
    label: &str,
    folder: &std::path::Path,
    chosen: bool,
    actions: &mut Vec<Action>,
    change: Action,
    open: impl FnOnce() -> Action,
) -> bool {
    let mut default = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(label);
        if ui.small_button("Change…").clicked() {
            actions.push(change);
        }
        if ui.small_button("Open").on_hover_text("Show the folder").clicked() {
            actions.push(open());
        }
        if chosen && ui.small_button("Default").on_hover_text("Back to the usual folder").clicked() {
            default = true;
        }
        ui.label(RichText::new(folder.display().to_string()).weak());
    });
    default
}

/// Exporting: the encoder's settings, the part marked, and the queue.
fn export(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    use crate::export::{Codec, Container, ExportRate, ExportSize, State};
    ui.heading("Export");
    let x = &mut s.export;
    let e = &v.export;
    ui.label(
        RichText::new(
            "Saves the video as it's shown (enhanced, with the sharpening, film grain and crop) to a file, \
             encoded on the GPU. The sound, subtitles and chapters are copied as they are.",
        )
        .weak(),
    );
    if !e.codecs.is_empty() && !e.codecs.contains(&x.codec) {
        x.codec = e.codecs[0];
    }
    ui.horizontal(|ui| {
        ui.label("Codec");
        egui::ComboBox::from_id_salt("export codec").selected_text(x.codec.label()).show_ui(ui, |ui| {
            for c in Codec::ALL {
                ui.add_enabled_ui(e.codecs.is_empty() || e.codecs.contains(&c), |ui| {
                    ui.selectable_value(&mut x.codec, c, c.label());
                });
            }
        });
        ui.label("in");
        for c in Container::ALL {
            ui.radio_value(&mut x.container, c, c.label());
        }
    });
    ui.horizontal(|ui| {
        ui.label("Size");
        egui::ComboBox::from_id_salt("export size")
            .selected_text(x.size.label())
            .show_ui(ui, |ui| {
                for z in ExportSize::ALL {
                    ui.selectable_value(&mut x.size, z, z.label());
                }
            })
            .response
            .on_hover_text("VSR upscales to it; the picture's shape is kept.");
        ui.label("Frame rate");
        egui::ComboBox::from_id_salt("export rate")
            .selected_text(x.rate.label())
            .show_ui(ui, |ui| {
                for r in ExportRate::ALL {
                    ui.selectable_value(&mut x.rate, r, r.label());
                }
            })
            .response
            .on_hover_text("Above the video's own, new frames are made between its frames (NVIDIA frame generation).");
    });
    ui.horizontal(|ui| {
        ui.radio_value(&mut x.constant_quality, true, "Quality");
        ui.radio_value(&mut x.constant_quality, false, "Bitrate");
        if x.constant_quality {
            ui.add(egui::Slider::new(&mut x.quality, 1..=51).text("CQ")).on_hover_text(
                "Lower is better and bigger: 18 to 20 looks as good as the picture, 23 is a good balance, \
                 28 and up is small.",
            );
        } else {
            ui.add(egui::Slider::new(&mut x.mbps, 1.0..=400.0).logarithmic(true).suffix(" Mb/s"));
        }
    });
    ui.horizontal(|ui| {
        ui.label("Preset");
        ui.add(egui::Slider::new(&mut x.preset, 1..=7).custom_formatter(|p, _| format!("P{p}")))
            .on_hover_text("P1 is fastest, P7 compresses best (and is slowest).");
        let h264 = x.codec == Codec::H264;
        let mut ten = x.ten_bit && !h264;
        ui.add_enabled(!h264, egui::Checkbox::new(&mut ten, "10-bit"))
            .on_disabled_hover_text("NVIDIA's H.264 encoder is 8-bit only: HEVC and AV1 do 10-bit (and HDR).")
            .on_hover_text("Smoother gradients (no banding) for about the same size. 8-bit plays on more old devices.");
        if !h264 {
            x.ten_bit = ten;
        } else {
            ui.label(RichText::new("H.264 is 8-bit: HEVC or AV1 for 10-bit and HDR").weak());
        }
    });
    ui.horizontal(|ui| {
        let h264 = x.codec == Codec::H264;
        let mut keep = x.keep_hdr && !h264;
        let r = ui.add_enabled(!h264 && (e.hdr || v.video.is_none()), egui::Checkbox::new(&mut keep, "Keep HDR"));
        let r = if h264 { r.on_disabled_hover_text("H.264 is 8-bit only, so HDR is tone mapped to SDR.") } else { r };
        r.on_hover_text(
            "HDR video is saved as HDR10 (10-bit, PQ). Off: tone mapped to SDR. SDR video is saved as SDR.",
        );
        if !h264 {
            x.keep_hdr = keep;
        }
        ui.checkbox(&mut x.audio, "Sound");
        ui.checkbox(&mut x.subtitles, "Subtitles")
            .on_hover_text("MP4 holds only text subtitles of its own kind; MKV holds them all (and their fonts).");
    });
    let folder = x.folder();
    if folder_row(ui, "Saved to", &folder, x.folder.is_some(), actions, Action::ChooseExportFolder, || {
        Action::OpenFolder(folder.clone(), None)
    }) {
        x.folder = None;
    }

    // The part.
    let at = v.position;
    let (from, to) = e.marks;
    ui.horizontal_wrapped(|ui| {
        ui.label("Part");
        let part = match (from, to) {
            (None, None) => "all of it".to_string(),
            (a, b) => format!(
                "{} to {}",
                a.map_or("the start".into(), crate::export::clock),
                b.map_or("the end".into(), crate::export::clock)
            ),
        };
        ui.label(RichText::new(part).strong());
        ui.add_enabled_ui(v.video.is_some(), |ui| {
            if ui
                .small_button("Start here")
                .on_hover_text(format!("Export from here{}", s.shortcuts.hint(Act::MarkIn)))
                .clicked()
            {
                actions.push(Action::SetMarks(Some(at), to.filter(|&t| t > at)));
            }
            if ui
                .small_button("End here")
                .on_hover_text(format!("Export to here{}", s.shortcuts.hint(Act::MarkOut)))
                .clicked()
            {
                actions.push(Action::SetMarks(from.filter(|&f| f < at), Some(at)));
            }
            if (from, to) != (None, None) && ui.small_button("All of it").clicked() {
                actions.push(Action::SetMarks(None, None));
            }
        });
    });
    ui.horizontal(|ui| {
        if ui
            .add_enabled(v.video.is_some(), egui::Button::new("Export"))
            .on_hover_text(format!("Adds the open video to the queue{}", s.shortcuts.hint(Act::Export)))
            .clicked()
        {
            actions.push(Action::ExportThis);
        }
        if ui
            .add_enabled(e.list_len > 0, egui::Button::new(format!("Export the playlist ({})", e.list_len)))
            .on_hover_text("Adds every video in the playlist (all of each) to the queue")
            .clicked()
        {
            actions.push(Action::ExportList);
        }
    });

    // The queue.
    if e.rows.is_empty() {
        return;
    }
    ui.add_space(4.0);
    for (i, r) in e.rows.iter().enumerate() {
        let p = &r.progress;
        ui.horizontal(|ui| {
            let name = match &r.part {
                Some(part) => format!("{} ({part})", r.name),
                None => r.name.clone(),
            };
            ui.label(RichText::new(name).strong()).on_hover_text(r.output.display().to_string());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if p.state.over() {
                    if ui.small_button("Remove").on_hover_text("Take it off the list").clicked() {
                        actions.push(Action::RemoveExport(i));
                    }
                    if matches!(p.state, State::Failed(_) | State::Cancelled)
                        && ui.small_button("Retry").on_hover_text("Export it again, as it was set up").clicked()
                    {
                        actions.push(Action::RetryExport(i));
                    }
                    if p.state == State::Done && ui.small_button("Show").clicked() {
                        let dir = r.output.parent().map(|d| d.to_path_buf()).unwrap_or_default();
                        actions.push(Action::OpenFolder(dir, Some(r.output.clone())));
                    }
                } else if ui.small_button("Cancel").clicked() {
                    actions.push(Action::CancelExport(i));
                }
            });
        });
        let mb = p.bytes as f64 / 1e6;
        match &p.state {
            State::Waiting => {
                ui.label(RichText::new("Waiting").weak());
            }
            State::Starting => {
                ui.add(egui::ProgressBar::new(0.0).text("Starting…").animate(true));
            }
            State::Running => {
                let eta = p.eta().map_or(String::new(), |s| format!(", {} left", crate::export::clock(s)));
                let text = format!("{:.0}%  {:.1} fps{eta}, {mb:.0} MB", p.fraction() * 100.0, p.fps);
                ui.add(egui::ProgressBar::new(p.fraction()).text(text));
            }
            State::Done => {
                let size = p.size.map_or(String::new(), |(w, h)| format!("{w}×{h} "));
                let speed = if p.elapsed > 0.0 { p.frames as f64 / p.elapsed } else { 0.0 };
                ui.label(
                    RichText::new(format!(
                        "Done: {size}{:.3} fps, {mb:.0} MB, in {} ({speed:.1} fps)",
                        p.rate,
                        crate::export::clock(p.elapsed)
                    ))
                    .color(GREEN),
                );
            }
            State::Failed(why) => {
                ui.colored_label(RED, format!("Failed: {why}"));
            }
            State::Cancelled => {
                ui.label(RichText::new("Cancelled").weak());
            }
        }
        for n in &p.notes {
            ui.label(RichText::new(n).weak());
        }
    }
    if e.rows.iter().any(|r| r.progress.state.over()) && ui.small_button("Clear the finished").clicked() {
        actions.push(Action::ClearExports);
    }
}

/// The keyboard shortcuts: a preset, and any key given a job of the user's choosing.
fn keys(ui: &mut Ui, s: &mut Settings, st: &mut PanelState) {
    ui.heading("Keys");
    let k = &mut s.shortcuts;
    ui.horizontal(|ui| {
        ui.label("Start from");
        for p in [KeyPreset::Sharpsight, KeyPreset::MpcHc] {
            ui.radio_value(&mut k.preset, p, p.label());
        }
    })
    .response
    .on_hover_text("MPC-HC's: its default keys, for what both players do.");
    if !k.changes.is_empty() && ui.small_button(format!("Undo my {} changes", k.changes.len())).clicked() {
        k.changes.clear();
    }
    egui::CollapsingHeader::new("Every key").id_salt("keys").show(ui, |ui| {
        egui::Grid::new("keys-grid").striped(true).num_columns(3).show(ui, |ui| {
            for act in Act::ALL {
                ui.label(act.label());
                let keys = k.keys_for(act);
                if st.capture == Some(act) {
                    ui.label(RichText::new("Press a key… (Esc: never mind)").color(AMBER));
                } else {
                    ui.label(
                        RichText::new(if keys.is_empty() { "–".to_string() } else { keys.join(", ") }).monospace(),
                    );
                }
                ui.horizontal(|ui| {
                    if ui.small_button("Add").on_hover_text("Give this a key (another, if it has one)").clicked() {
                        st.capture = Some(act);
                    }
                    if !keys.is_empty() && ui.small_button("Clear").on_hover_text("No key for this").clicked() {
                        for key in &keys {
                            k.set(key, None);
                        }
                    }
                });
                ui.end_row();
            }
        });
    });
}

/// Deinterlacing and inverse telecine.
fn deinterlace(ui: &mut Ui, v: &View, s: &mut Settings) {
    use crate::settings::{DeintMode, Deinterlace};
    ui.heading("Interlaced video");
    let d = &mut s.deinterlace;
    match v.frame.and_then(|f| f.fields.as_deref()) {
        Some(n) => {
            badge(ui, GREEN, "Fields handled on the GPU");
            ui.label(n);
        }
        None if d.mode == DeintMode::Off => {
            ui.label(RichText::new("Off: pictures are shown as they are, combing and all.").color(AMBER));
        }
        None => {
            ui.label(RichText::new("This video's progressive: nothing to do.").weak());
        }
    }
    ui.horizontal(|ui| {
        ui.label("Deinterlace");
        ui.radio_value(&mut d.mode, DeintMode::Auto, "Auto").on_hover_text(
            "Pictures flagged interlaced (or combed, though flagged progressive) are looked at section by \
             section, and each handled as what it is: film, video, or progressive.",
        );
        ui.radio_value(&mut d.mode, DeintMode::Always, "Always").on_hover_text(
            "Every picture deinterlaced as video, whatever the flags say (top field first unless flagged).",
        );
        ui.radio_value(&mut d.mode, DeintMode::Off, "Off");
    });
    ui.add_enabled_ui(d.mode != DeintMode::Off, |ui| {
        ui.checkbox(&mut d.film, "Find film and undo 3:2 pulldown").on_hover_text(
            "Film on NTSC DVDs and broadcasts is spread over fields in a 3:2 pattern. Found, the fields \
             are matched back into the film's own frames, and the repeated ones dropped: 23.976 fps, \
             as shot, at full detail, with nothing made up. Off, it's deinterlaced like video.",
        );
        ui.checkbox(&mut d.field_rate, "Video at the field rate (50 / 59.94 fps)").on_hover_text(
            "Video shot interlaced has a moment in each field. Each is made a frame (motion adaptive: \
             still detail kept from both fields, moving parts filled in from the one), so motion's as \
             smooth as it was on a TV. Off: half as many frames, each from its first field.",
        );
        ui.checkbox(&mut d.motion, "Follow motion when filling in (motion compensated)").on_hover_text(
            "Before filling in a field's missing rows, each 16x16 block is followed (to half a sample) \
             into the fields either side, so pans and moving detail are filled in from where they \
             really were rather than blurred. A little more GPU time. Off: plain motion adaptive.",
        );
        ui.add_enabled(
            d.mode == DeintMode::Auto,
            egui::Checkbox::new(&mut d.detect_combing, "Look for combing in progressive video"),
        )
        .on_hover_text(
            "Some files are flagged progressive but carry interlaced or telecined pictures. This \
                 watches for combing, and handles them as fields when it's found.",
        );
    });
    if *d != Deinterlace::default() && ui.small_button("Default settings").clicked() {
        *d = Deinterlace::default();
    }
}

/// How HDR video's shown: on the display as HDR, or tone mapped, and how.
fn hdr(ui: &mut Ui, v: &View, s: &mut Settings) {
    ui.heading("HDR");
    let d = v.display;
    let o = &mut s.hdr_output;
    let nits = |n: Option<f32>| n.map_or("?".to_string(), |n| format!("{n:.0}"));
    match d.hdr_mode {
        Some(true) if d.capable => {
            badge(ui, GREEN, "HDR display");
            ui.label(
                RichText::new(format!(
                    "Peak {} nits, SDR white {} nits (as it reports them)",
                    nits(d.peak),
                    nits(d.sdr_white)
                ))
                .weak(),
            );
        }
        Some(true) => {
            badge(ui, AMBER, "HDR display, but this window can't be drawn in HDR");
            ui.label(RichText::new("HDR video is tone mapped to SDR.").weak());
        }
        Some(false) => {
            ui.label("SDR display: HDR video is tone mapped to it.");
        }
        None => {
            ui.label("Taken as an SDR display: HDR video is tone mapped to it.");
        }
    }
    if let Some(f) = v.frame {
        if f.hdr_out && d.drawing_hdr {
            badge(ui, GREEN, "This video is shown in HDR");
        } else if f.hdr_source {
            ui.label(RichText::new("This HDR video is tone mapped to SDR.").weak());
        }
        if let Some(p) = f.measured_peak {
            ui.label(format!("This scene: {p:.0} nits at its brightest"));
        }
    }
    egui::Grid::new("hdr").num_columns(2).show(ui, |ui| {
        if !MAC {
            ui.label("On HDR displays");
            ui.checkbox(&mut o.use_hdr_display, "Show HDR as HDR").on_hover_text(
                "With Windows' HDR on, HDR video goes to the display as HDR. Off, it's tone mapped to SDR \
                 as on any display.",
            );
            ui.end_row();
        }
        ui.label("Highlights");
        ui.horizontal(|ui| {
            ui.radio_value(&mut o.tone_map, true, "Tone map")
                .on_hover_text("BT.2390: highlights brighter than the display are rolled off smoothly.");
            ui.radio_value(&mut o.tone_map, false, "Clip")
                .on_hover_text("Shown as they are, up to the display's brightest; beyond that, clipped.");
        });
        ui.end_row();
        ui.label("Brightness");
        ui.checkbox(&mut o.measure, "Measure each scene").on_hover_text(
            "Tone maps for how bright each scene really is, rather than the whole film's metadata: dark \
             scenes aren't dimmed for highlights they don't have.",
        );
        ui.end_row();
        ui.label("SDR displays").on_hover_text(
            "The HDR brightness shown as the display's white. Lower is brighter; 203 nits is the \
             reference (BT.2408).",
        );
        ui.add(egui::Slider::new(&mut o.sdr_white, 80.0..=500.0).suffix(" nits as white").fixed_decimals(0));
        ui.end_row();
        if MAC {
            // Macs are drawn in SDR: HDR is always tone mapped.
            return;
        }
        ui.label("Display peak").on_hover_text("What an HDR display can show, if it reports it wrong.");
        ui.horizontal(|ui| {
            let mut own = o.display_peak > 0.0;
            if ui.checkbox(&mut own, "").changed() {
                o.display_peak = if own { d.peak.unwrap_or(1000.0) } else { 0.0 };
            }
            if own {
                ui.add(egui::Slider::new(&mut o.display_peak, 200.0..=4000.0).suffix(" nits").fixed_decimals(0));
            } else {
                ui.label(RichText::new(format!("as reported ({})", nits(d.peak))).weak());
            }
        });
        ui.end_row();
        ui.label("SDR white").on_hover_text(
            "On an HDR display: how bright the controls and subtitles are. Normally Windows' \
             \"SDR content brightness\".",
        );
        ui.horizontal(|ui| {
            let mut own = o.hdr_sdr_white > 0.0;
            if ui.checkbox(&mut own, "").changed() {
                o.hdr_sdr_white = if own { d.sdr_white.unwrap_or(203.0) } else { 0.0 };
            }
            if own {
                ui.add(egui::Slider::new(&mut o.hdr_sdr_white, 80.0..=480.0).suffix(" nits").fixed_decimals(0));
            } else {
                ui.label(RichText::new(format!("Windows' ({})", nits(d.sdr_white))).weak());
            }
        });
        ui.end_row();
    });
    if ui.small_button("Default HDR settings").clicked() {
        *o = Default::default();
    }
    if MAC {
        return;
    }

    ui.add_space(4.0);
    let h = &mut s.enhance.hdr;
    who(ui, "SDR video as HDR", if h.ours { "Sharpsight" } else { "NVIDIA" });
    let showing_hdr = d.hdr_mode == Some(true) && d.capable && s.hdr_output.use_hdr_display;
    ui.checkbox(&mut h.enabled, "Make SDR video HDR").on_hover_text(
        "SDR video's brightness and colour stretched out for an HDR display: the middle tones \
         stay as bright as SDR is shown, and highlights go brighter.",
    );
    if h.enabled {
        ui.horizontal(|ui| {
            ui.label("Made by");
            ui.radio_value(&mut h.ours, false, "RTX HDR").on_hover_text(
                "NVIDIA's RTX HDR (a neural network), as NVIDIA's app does for games and the browser. \
                 Needs NVIDIA's SDK.",
            );
            ui.radio_value(&mut h.ours, true, "Sharpsight").on_hover_text(
                "Sharpsight's own: a formula, not a network. Middle tones are kept as SDR shows them, \
                 and the brightest part of the picture is bent up towards the peak. Light on the GPU, \
                 and needs no SDK.",
            );
        });
        if !showing_hdr {
            ui.colored_label(AMBER, "Only on an HDR display with Windows' HDR on (and \"Show HDR as HDR\").");
        } else if let Some(e) = v.frame.and_then(|f| f.hdr_error.as_deref()) {
            ui.colored_label(RED, format!("SDR to HDR couldn't start: {e}"));
        } else if v.frame.is_some_and(|f| f.hdr_source) {
            ui.label(RichText::new("This video is HDR already.").weak());
        }
        egui::Grid::new("rtx-hdr").num_columns(2).show(ui, |ui| {
            ui.label("Peak").on_hover_text("The brightest highlights may go: about your display's peak.");
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut h.peak_nits, 400..=2000).suffix(" nits"));
                if let Some(p) = d.peak
                    && ui.small_button("Display's").on_hover_text(format!("{p:.0} nits")).clicked()
                {
                    h.peak_nits = (p.round() as u32).clamp(400, 2000);
                }
            });
            ui.end_row();
            ui.label("Middle grey").on_hover_text(if h.ours {
                "How bright the picture's middle tones are made. 50 is as bright as Windows shows SDR \
                 (its SDR content brightness); 100 is twice that."
            } else {
                "How bright the picture's middle tones are made. 50 is the default."
            });
            ui.add(egui::Slider::new(&mut h.middle_gray, 10..=100));
            ui.end_row();
            ui.label("Contrast").on_hover_text(if h.ours {
                "Higher keeps more of the bright range as SDR had it and lifts only the brightest \
                 (lights, the sun, reflections); lower lifts all of it. 100 is the default."
            } else {
                "100 is neutral."
            });
            ui.add(egui::Slider::new(&mut h.contrast, 0..=200));
            ui.end_row();
            ui.label("Saturation").on_hover_text("100 is neutral.");
            ui.add(egui::Slider::new(&mut h.saturation, 0..=200));
            ui.end_row();
            ui.label("Debanding");
            ui.checkbox(&mut h.debanding, "Smooth banding in gradients").on_hover_text(if h.ours {
                "A trace of fine noise, so stretched gradients (skies, walls) don't show steps"
            } else {
                "RTX HDR's debanding"
            });
            ui.end_row();
        });
        if ui.small_button("Default settings").clicked() {
            *h = crate::settings::Hdr { enabled: true, ours: h.ours, ..Default::default() };
        }
    }
}

/// Subtitle timing, size, place and look, and second subtitles.
fn subtitles(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    ui.heading("Subtitles");
    if let Some(e) = v.subs_error {
        ui.colored_label(AMBER, e);
    }
    let sub = &mut s.subtitles;
    egui::Grid::new("subs").num_columns(2).show(ui, |ui| {
        ui.label("Delay").on_hover_text("Z / X: 0.1 s earlier / later");
        ui.horizontal(|ui| {
            ui.add(
                egui::Slider::new(&mut sub.delay, -10.0..=10.0)
                    .step_by(0.05)
                    .suffix(" s")
                    .clamping(egui::SliderClamping::Never),
            );
            if ui.small_button("0").on_hover_text("No delay").clicked() {
                sub.delay = 0.0;
            }
        });
        ui.end_row();
        ui.label("Size");
        ui.add(egui::Slider::new(&mut sub.scale, 0.3..=3.0).fixed_decimals(2).suffix("×"))
            .on_hover_text("Of dialogue; signs and placed text keep their size");
        ui.end_row();
        ui.label("Raise");
        ui.add(egui::Slider::new(&mut sub.raise, 0.0..=40.0).fixed_decimals(0).suffix("%"))
            .on_hover_text("Lifts bottom dialogue, by a share of the picture's height");
        ui.end_row();
    });
    ui.checkbox(&mut sub.in_black_bars, "Use the black bars")
        .on_hover_text("Dialogue may sit below the picture, in letterbox bars, rather than over it");

    ui.checkbox(&mut sub.restyle, "Restyle plain subtitles (SRT, WebVTT…)");
    ui.add_enabled_ui(sub.restyle, |ui| {
        let st = &mut sub.style;
        egui::Grid::new("subs-style").num_columns(2).show(ui, |ui| {
            ui.label("Font");
            ui.add(egui::TextEdit::singleline(&mut st.font).desired_width(160.0));
            ui.end_row();
            ui.label("Text size");
            ui.add(egui::Slider::new(&mut st.size, 20.0..=120.0).fixed_decimals(0).suffix(" px"))
                .on_hover_text("On a 1080-line picture; scales with the video");
            ui.end_row();
            ui.label("Outline");
            ui.add(egui::Slider::new(&mut st.outline, 0.0..=10.0).fixed_decimals(1).suffix(" px"));
            ui.end_row();
            ui.label("Shadow");
            ui.add(egui::Slider::new(&mut st.shadow, 0.0..=10.0).fixed_decimals(1).suffix(" px"));
            ui.end_row();
            ui.label("Colours");
            ui.horizontal(|ui| {
                colour(ui, &mut st.colour, "Text");
                colour(ui, &mut st.outline_colour, "Outline");
                colour(ui, &mut st.shadow_colour, "Shadow");
            });
            ui.end_row();
        });
        ui.checkbox(&mut st.bold, "Bold");
        ui.checkbox(&mut sub.restyle_ass, "Restyle ASS dialogue too")
            .on_hover_text("Ordinary dialogue in ASS scripts gets this style; signs and typesetting keep theirs");
        if ui.button("Default look").clicked() {
            sub.style = Default::default();
        }
    });

    if let Some(t) = v.tracks.filter(|t| t.subtitles.len() > 1) {
        let name = |i: Option<usize>| i.map_or("None".to_string(), |i| t.subtitles[i].label.clone());
        ui.horizontal(|ui| {
            ui.label("Second subtitles").on_hover_text("Shown at the top as well, for learning a language");
            egui::ComboBox::from_id_salt("second-subs").selected_text(name(v.sub2_track)).show_ui(ui, |ui| {
                for i in std::iter::once(None).chain((0..t.subtitles.len()).map(Some)) {
                    if ui.selectable_label(v.sub2_track == i, name(i)).clicked() {
                        actions.push(Action::SecondSubtitles(i));
                    }
                }
            });
        });
    }
}

fn colour(ui: &mut Ui, c: &mut [u8; 4], tip: &str) {
    let mut c32 = Color32::from_rgba_unmultiplied(c[0], c[1], c[2], c[3]);
    if ui.color_edit_button_srgba(&mut c32).on_hover_text(tip).changed() {
        *c = c32.to_srgba_unmultiplied();
    }
}

/// Which tracks play by themselves: languages wanted, most first, and when subtitles come on.
fn languages(ui: &mut Ui, s: &mut Settings, st: &mut PanelState) {
    ui.heading("Languages");
    ui.label(RichText::new("Most wanted first, separated by commas: \"Japanese, English\" or \"ja, en\".").weak());
    lang_field(ui, "Sound", &mut s.audio_languages, &mut st.audio_langs);
    lang_field(ui, "Subtitles", &mut s.subtitle_languages, &mut st.sub_langs);
    ui.label("Subtitles come on");
    for (mode, text, tip) in [
        (
            SubMode::Auto,
            "When the sound isn't in a subtitle language",
            "A Japanese film gets English subtitles; an English one only its forced ones.",
        ),
        (SubMode::Always, "Always", "Full subtitles in a subtitle language whenever there are some."),
        (SubMode::ForcedOnly, "Only forced ones", "Just the forced subtitles, for foreign dialogue."),
        (SubMode::Off, "Never by themselves", "Only forced subtitles the file says to show."),
    ] {
        ui.radio_value(&mut s.subtitle_mode, mode, text).on_hover_text(tip);
    }
    ui.label(RichText::new("Picking a track by hand is remembered for the rest of that folder.").weak());
}

fn lang_field(ui: &mut Ui, name: &str, langs: &mut Vec<String>, editing: &mut Option<String>) {
    ui.horizontal(|ui| {
        ui.label(name);
        let text = editing.get_or_insert_with(|| langs.join(", "));
        let r = ui.add(egui::TextEdit::singleline(text).desired_width(f32::INFINITY));
        if r.changed() {
            *langs = text.split(',').map(str::trim).filter(|l| !l.is_empty()).map(String::from).collect();
        }
        if !r.has_focus() {
            *editing = None;
        }
    });
    // What each was understood as, so a typo shows.
    let read: Vec<String> = langs
        .iter()
        .map(|l| match sharpsight_subs::language::normalize(l) {
            Some(c) => c.display_name(),
            None => format!("\"{l}\" (not a language I know)"),
        })
        .collect();
    let text = if read.is_empty() { "Any (the file's default)".to_string() } else { read.join(", then ") };
    ui.label(RichText::new(text).weak());
}

fn decoding(ui: &mut Ui, v: &View, s: &mut Settings) {
    ui.heading("Video");
    let Some(info) = v.video else {
        if v.no_gpu.is_some() {
            badge(
                ui,
                RED,
                if MAC { "Metal didn't start: nothing can play" } else { "No NVIDIA GPU: nothing can play" },
            );
        } else {
            ui.label("Nothing open. Drop a video on the window, or press Open.");
        }
        return;
    };
    match v.frame.map(|f| &f.path) {
        Some(DecodePath::Gpu) if cfg!(target_os = "macos") => badge(ui, GREEN, "Decoding on the GPU (VideoToolbox)"),
        Some(DecodePath::Gpu) => badge(ui, GREEN, "Decoding on the GPU (NVDEC)"),
        Some(DecodePath::Cpu { reason }) => {
            badge(ui, AMBER, "Decoding on the CPU");
            ui.label(RichText::new(reason).color(AMBER));
        }
        None => {
            ui.label("Starting…");
        }
    }
    egui::Grid::new("video-info").num_columns(2).striped(true).show(ui, |ui| {
        if !info.codec.is_empty() {
            ui.label("Codec");
            value(ui, &info.codec);
            ui.end_row();
        }
        ui.label("Size");
        let turned = match info.turns {
            1 => ", turned 90° clockwise",
            2 => ", turned upside down",
            3 => ", turned 90° anticlockwise",
            _ => "",
        };
        value(ui, format!("{} × {}{turned}", info.width, info.height));
        ui.end_row();
        ui.label("Frame rate");
        value(ui, format!("{:.3} fps", info.fps));
        ui.end_row();
        if let Some(f) = v.frame {
            ui.label("Enhancement");
            value(ui, &f.chain);
            ui.end_row();
        }
    });
    if let Some(f) = v.frame {
        details(ui, "video-details", "More about the picture", &mut s.show_details, |ui| {
            egui::Grid::new("video-more").num_columns(2).striped(true).show(ui, |ui| {
                ui.label("Format");
                value(ui, &f.format);
                ui.end_row();
                ui.label("Colour");
                value(ui, &f.colour);
                ui.end_row();
                ui.label("Precision").on_hover_text(
                    "How finely the colours are carried to the screen. Deeper video goes through VSR in 10 bits \
                     (all it takes beside 8), or without VSR in 16-bit floats, dithered to the display.",
                );
                value(ui, &f.precision);
                ui.end_row();
                if let Some(n) = &f.fields {
                    ui.label("Fields").on_hover_text(
                        "Interlaced video, as found section by section: film (3:2 pulldown) has its frames put \
                         back together, video shot interlaced has each field made a frame.",
                    );
                    value(ui, &**n);
                    ui.end_row();
                }
                ui.label("Shown at");
                value(ui, format!("{} × {}", f.output_size.0, f.output_size.1));
                ui.end_row();
            });
        });
    }
    if let Some(e) = v.frame.and_then(|f| f.vsr_error.as_deref()) {
        ui.colored_label(AMBER, format!("VSR isn't running: {e}"));
    }
}

/// A folded section, open or closed as it was last left.
fn details(ui: &mut Ui, id: &str, title: &str, open: &mut bool, body: impl FnOnce(&mut Ui)) {
    let r = egui::CollapsingHeader::new(RichText::new(title).weak()).id_salt(id).default_open(*open).show(ui, body);
    if r.header_response.clicked() {
        *open = !*open;
    }
}

/// A value in a two-column grid: wraps, rather than widening the panel (which would resize
/// the video, and rebuild VSR).
fn value(ui: &mut Ui, text: impl Into<egui::WidgetText>) {
    ui.add(egui::Label::new(text).wrap());
}

fn performance(ui: &mut Ui, v: &View, s: &mut Settings, actions: &mut Vec<Action>) {
    ui.heading("Performance");
    let speed = s.speed;
    let sm = v.summary;
    // Made from fields, the rate's what that makes (59.94 from 29.97i, 23.976 from film).
    // Played faster or slower, as many more or fewer a second.
    let fps = (v.frame.and_then(|f| f.rate).or(v.video.map(|i| i.fps)).unwrap_or(0.0) * speed) as f32;
    // With frame generation, more pictures a second are shown than the video has.
    let made = v.frame.and_then(|f| f.shown_rate).map(|r| r as f32);
    let shown_fps = made.unwrap_or(fps);
    if v.playing {
        let colour = if shown_fps <= 0.0 || sm.fps >= shown_fps * 0.97 { GREEN } else { AMBER };
        match made {
            Some(r) => {
                ui.label(
                    RichText::new(format!("{:.1} of {:.0} pictures a second", sm.fps, r)).color(colour).size(16.0),
                )
                .on_hover_text(
                    "Pictures shown a second, over the last second, against the rate frame generation makes \
                     the video up to.",
                );
                let of = if (speed - 1.0).abs() < 0.01 { String::new() } else { format!(" at {speed}x speed") };
                ui.label(RichText::new(format!("{fps:.1} of them the video's own{of}, the rest made")).weak());
            }
            None => {
                ui.label(RichText::new(format!("{:.1} of {:.3} fps", sm.fps, shown_fps)).color(colour).size(16.0))
                    .on_hover_text("New frames shown a second, over the last second, against the video's frame rate.");
            }
        }
    } else {
        ui.label(RichText::new("Paused").size(16.0)).on_hover_text("Timings are from the last second played.");
    }

    if fps > 0.0 {
        let budget = 1000.0 / fps;
        if let Some(gpu) = sm.gpu {
            let share = gpu.mean / budget;
            let colour = if share < 0.6 {
                GREEN
            } else if share < 0.9 {
                AMBER
            } else {
                RED
            };
            ui.add(egui::ProgressBar::new(share.min(1.0)).fill(colour).corner_radius(2.0).text(format!(
                "GPU {:.1} ms of the {:.1} ms a frame has ({:.0}%)",
                gpu.mean,
                budget,
                share * 100.0
            )));
        }
    }
    ui.horizontal(|ui| {
        ui.label(format!("Dropped {}", v.dropped))
            .on_hover_text("Frames made but skipped, because a later one was already due");
        ui.label(format!("Late {}", v.late))
            .on_hover_text("Frames shown after they were due, because they weren't ready");
        if ui.small_button("Reset").clicked() {
            actions.push(Action::ResetCounts);
        }
    });
    if v.behind && s.enhance.enabled && !s.enhance.auto {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new("The GPU can't keep up: frames are skipped to stay with the sound.").color(AMBER));
            if ui
                .small_button("Use Auto")
                .on_hover_text("Chooses the best upscaler level and frame generation quality the GPU keeps up with")
                .clicked()
            {
                s.enhance.auto = true;
            }
        });
    }
    details(ui, "stage-details", "Time by stage", &mut s.show_stages, |ui| {
        egui::Grid::new("stages").num_columns(3).striped(true).show(ui, |ui| {
            ui.label(RichText::new("Stage").strong());
            ui.label(RichText::new("mean ms").strong());
            ui.label(RichText::new("95% ms").strong());
            ui.end_row();
            let rows: [(&str, Option<Timing>, &str); 16] = [
                ("Decode", sm.decode, "Waiting for the decoder (CPU time)"),
                ("Upload", sm.upload, "Copying CPU-decoded frames to the GPU"),
                ("Fields", sm.deint, "Deinterlacing or inverse telecine, on the GPU (with its waits)"),
                (
                    "Shrink",
                    sm.shrink,
                    "Shown well below its size, the picture's shrunk first, so the rest works on fewer pixels",
                ),
                ("Denoise", sm.denoise, "Denoising (a network, on the GPU)"),
                ("Deblur", sm.deblur, "Motion deblur (a network, on the GPU)"),
                ("Skin", sm.skin, "Skin texture (a small network, on the GPU)"),
                ("Steady", sm.steady, "Finding the camera's motion, to steady it (CPU time)"),
                ("Convert", sm.convert, "YUV to RGB on the GPU"),
                ("Restore", sm.restore, "Denoise / deblur (VSR, same size)"),
                ("Upscale", sm.upscale, "Upscaling (VSR, or Sharpsight's)"),
                ("HDR", sm.hdr, "SDR made HDR (RTX HDR, or Sharpsight's)"),
                ("Readback", sm.readback, "Copying the result for display"),
                ("Frame gen", sm.framegen, "Making the in-betweens before each frame (with their copies)"),
                (
                    "Display",
                    sm.display,
                    "Drawing the window (CPU time, not counting the wait for the display's refresh)",
                ),
                (
                    "Shown late",
                    sm.pacing,
                    "How long after it was due each new frame was presented: up to a refresh at a fixed \
                     refresh rate, near none with variable refresh (G-Sync, FreeSync)",
                ),
            ];
            for (name, t, hint) in rows {
                if t.is_none() && matches!(name, "Upload" | "Fields" | "Restore" | "HDR" | "Frame gen" | "Shown late") {
                    continue;
                }
                let (a, b) = ms(t);
                ui.label(name).on_hover_text(hint);
                ui.label(RichText::new(a).monospace());
                ui.label(RichText::new(b).monospace());
                ui.end_row();
            }
            if let Some(t) = v.subs_ms {
                ui.label("Subtitles").on_hover_text("Drawing the last change of subtitles (CPU time)");
                ui.label(RichText::new(format!("{t:.2}")).monospace());
                ui.label("");
                ui.end_row();
            }
        });

        if fps > 0.0 {
            let budget = 1000.0 / fps;
            let vsr = sm.upscale.map_or(0.0, |t| t.mean) + sm.restore.map_or(0.0, |t| t.mean);
            if vsr > 0.0 {
                ui.label(format!("VSR takes {:.0}% of each frame's time", vsr / budget * 100.0));
            }
            if let Some(t) = sm.hdr {
                ui.label(format!("SDR to HDR takes {:.0}% of each frame's time", t.mean / budget * 100.0));
            }
            if let Some(t) = sm.framegen {
                ui.label(format!("Frame generation takes {:.0}% of each frame's time", t.mean / budget * 100.0));
            }
        }
    });
}

/// What VSR makes with the output size chosen, for the video open as it's shown: so a
/// choice that changes nothing here (Supersample at a whole multiple) or costs a lot (past
/// 4K) says so.
/// What Sharpsight's upscaler makes of the open video at the size it's shown.
fn ours_note(ui: &mut Ui, v: &View, supersample: bool) {
    let (Some(video), Some(target)) = (v.video, v.target.filter(|t| t.0 > 0 && t.1 > 0)) else { return };
    let (w, h) = v.frame.map_or((video.width, video.height), |f| f.source_size);
    let text = if (target.0 > w && target.1 > h) || supersample {
        format!("Sharpsight makes {} × {}, then it's scaled to {} × {}", w * 2, h * 2, target.0, target.1)
    } else if cfg!(target_os = "macos") {
        format!("Shown no bigger than the video ({w} × {h}), so it's scaled plainly")
    } else {
        format!("Shown no bigger than the video ({w} × {h}): VSR cleans it up at that size")
    };
    ui.label(RichText::new(text).weak().small());
}

fn output_note(ui: &mut Ui, v: &View, e: &Enhance) {
    let (Some(video), Some(target)) = (v.video, v.target.filter(|t| t.0 > 0 && t.1 > 0)) else { return };
    let source = v.frame.map_or((video.width, video.height), |f| f.source_size);
    let size = |(w, h): (u32, u32)| format!("{w} × {h}");
    let made = crate::engine::upscale_size(e, source, target);
    let fit = crate::engine::upscale_size(&Enhance { output: OutputSize::Fit, ..e.clone() }, source, target);
    let mut text = match made {
        None => format!("VSR's off at this size: the display scales the video to {}", size(target)),
        Some(m) if m == source && m.0 >= target.0 && m.1 >= target.1 => {
            format!("VSR cleans up at the video's own size ({}), then it's scaled to {}", size(m), size(target))
        }
        Some(m) if m.0 > target.0 + 2 || m.1 > target.1 + 2 => {
            format!("VSR makes {}, then it's scaled down to {}", size(m), size(target))
        }
        Some(m) => format!("VSR makes {}, the size it's shown at", size(m)),
    };
    if e.output != OutputSize::Fit && made == fit {
        let r = (target.0 as f64 / source.0.max(1) as f64).max(target.1 as f64 / source.1.max(1) as f64);
        let why = if e.output != OutputSize::Supersample {
            ""
        } else if r <= 1.0 {
            " (it's shown no bigger than the video)"
        } else if (r - r.round()).abs() < 0.05 {
            " (it's shown at a whole multiple already)"
        } else {
            " (the next multiple would pass 4K)"
        };
        text += &format!(": the same as Fit here{why}");
    }
    ui.label(RichText::new(text).weak());
    if let Some((w, h)) = made
        && u64::from(w) * u64::from(h) > 3840 * 2160 * 21 / 20
    {
        ui.label(
            RichText::new("Past 4K: much more GPU time, for little that shows once it's scaled down").color(AMBER),
        );
    }
}

fn settings(ui: &mut Ui, v: &View, s: &mut Settings, st: &mut PanelState, actions: &mut Vec<Action>) {
    profiles(ui, s, st, actions);
    ui.add_space(6.0);
    ui.heading("Enhance");
    let vsr_missing = v.frame.and_then(|f| f.vsr_error.as_deref()).is_some_and(|e| e.contains("isn't set up"));
    if vsr_missing || v.setup.is_some() {
        match v.setup {
            Some(status) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(status);
                });
            }
            None => {
                if ui.button("Download NVIDIA's Video Super Resolution (about 440 MB)").clicked() {
                    actions.push(Action::SetupVsr);
                }
            }
        }
    }
    ui.checkbox(&mut s.enhance.enabled, "Enhance the video (E)");

    let e = &mut s.enhance;
    ui.add_enabled_ui(e.enabled, |ui| {
        presets(ui, e);

        ui.checkbox(&mut e.auto, "Auto: the best the GPU keeps up with").on_hover_text(
            "Chooses the upscaler's level, and frame generation's quality, as it plays: the best that leaves the \
             GPU time to spare for every frame. Steps down at once when it falls behind, and back up only \
             after a while with room to spare.",
        );
        if e.auto
            && let Some(a) = v.frame.and_then(|i| i.auto.as_deref())
        {
            ui.label(RichText::new(a).weak());
        }

        // In the order the picture goes through them, each group saying whose it is.
        section(ui, "Before upscaling", "Sharpsight");
        ui.add(egui::Slider::new(&mut e.denoise, 0.0..=1.0).text("Denoise")).on_hover_text(
            "Takes off the noise a small sensor makes in low light \
             (phones, mostly), from a network trained for it that looks at this frame and the two \
             before: noise changes from frame to frame and detail doesn't. On test clips it brings \
             noisy video 4 dB closer to the clean original, twice what RTX Video's Denoise does. \
             It's meant for sensor noise: it takes some film grain off too, and softens clean video \
             a little, so leave it off for those. Comes before everything else. 0 is off.",
        );
        ui.add(egui::Slider::new(&mut e.motion_deblur, 0.0..=1.0).text("Motion deblur")).on_hover_text(
            "Takes some of the smear off things that move in video \
             shot with a slow shutter (phones in low light, mostly), from a network trained for it that \
             looks at this frame and the two before. It brings back real detail, not made-up sharpness, \
             but only some of it: long smears stay soft. Still parts are left alone. 0 is off.",
        );
        ui.add(egui::Slider::new(&mut e.skin, 0.0..=1.0).text("Skin texture")).on_hover_text(
            "Puts a fine, natural texture back on skin that noise \
             reduction smoothed waxy (phone video's worst for it), from a small network trained for \
             it. It's made up, not recovered: an even grain that moves with the face, not pores. It \
             follows skin tones, so wood, sand and the like in those colours get a little too. Best \
             on 1080p; costs under a millisecond a frame there on recent GPUs. 0 is off.",
        );
        ui.add(egui::Slider::new(&mut e.steady, 0.0..=1.0).text("Steady shaky video")).on_hover_text(
            "Holds a handheld or phone video's picture still \
             against the shake, keeping the camera's own moves such as pans. It crops the edges a \
             little to make room (2% each side at the lowest setting, 8% at the highest: higher \
             takes out bigger shakes). Takes out shifts, not turns. While playing only; exports \
             and screenshots aren't steadied. 0 is off.",
        );
        ui.add(egui::Slider::new(&mut e.deband, 0.0..=1.0).text("Debanding")).on_hover_text(
            "Smooths the steps compression leaves in skies, shadows and other soft gradients, \
             before upscaling, so the upscaler doesn't sharpen them. Edges and texture are left alone; higher \
             values smooth stronger steps, and at the top, faint texture too. 0 is off.",
        );
        ui.checkbox(&mut e.chroma_from_luma, "Sharper colour edges").on_hover_text(
            "Most video keeps colour at half the size of brightness. On, colour is brought back to \
             full size following the edges in the brightness, where the two line up, so red text or a \
             coloured outline is as sharp as the rest. Off, it's smoothly scaled.",
        );

        if MAC {
            e.restore.kind = RestoreKind::Off;
            e.upscale.upscaler = Upscaler::Sharpsight;
        } else {
            section(ui, "RTX Video clean-up", "NVIDIA");
            ui.horizontal(|ui| {
                ui.label("Clean-up").on_hover_text("A same-size pass before upscaling");
                ui.radio_value(&mut e.restore.kind, RestoreKind::Off, "Off");
                ui.radio_value(&mut e.restore.kind, RestoreKind::Denoise, "Denoise")
                    .on_hover_text("Removes noise and grain");
                ui.radio_value(&mut e.restore.kind, RestoreKind::Deblur, "Deblur").on_hover_text("Sharpens soft video");
            });
            if e.restore.kind != RestoreKind::Off {
                level_slider(ui, &mut e.restore.level, Family::Standard);
                ui.add(egui::Slider::new(&mut e.restore.strength, 0.0..=1.0).text("Strength"));
            }
        }
        // With the profile on Auto and a video open, a choice here is for this video only.
        let per_video = e.upscale.family == Family::Auto && v.source.is_some() && !s.source_carries_on;
        let (shown, hint) = match &v.source {
            Some(src) if per_video => match src.chosen {
                Some(f) => (Some(f), format!("{} Chosen for this video; others get Auto.", f.hint())),
                None => (None, format!("Auto: {}, from {}.", src.guess.0.label(), src.guess.1)),
            },
            _ => (Some(e.upscale.family), e.upscale.family.hint().to_string()),
        };
        // The family the controls below are for.
        let family = match (&v.source, shown) {
            (_, Some(f)) if f != Family::Auto => f,
            (Some(src), _) => src.guess.0,
            _ => Family::Standard,
        };
        let ours = e.upscale.upscaler == Upscaler::Sharpsight;
        section(ui, "Upscaling", if ours { "Sharpsight" } else { "NVIDIA" });
        if !MAC {
            ui.horizontal(|ui| {
                ui.label("Upscaler");
                ui.radio_value(&mut e.upscale.upscaler, Upscaler::Sharpsight, "Sharpsight").on_hover_text(
                    "Sharpsight's own upscaler, trained here: to twice the video's size (the display scales \
                     the rest), with detail that stays steady from frame to frame. Ultra is as good as RTX \
                     Video's best on test video, for about the same GPU time: from 1080p to 4K, about 2.5 ms a \
                     frame at Normal and 4.5 at Ultra on an RTX 5070 Ti.",
                );
                ui.radio_value(&mut e.upscale.upscaler, Upscaler::Vsr, "RTX Video").on_hover_text(
                    "NVIDIA's RTX Video Super Resolution: tuned to the source type, to any size, and with \
                     Sharpsight's upscaler blended in if you like.",
                );
            });
        }
        if ours {
            // Auto chooses the level.
            if !e.auto {
                level_slider(ui, &mut e.upscale.ours_level, Family::Sharpsight).on_hover_text(
                    "Ultra is a network that works at the video's own size, not half: more detail back, for \
                     about 1.5 times the GPU time.",
                );
            }
            ui.add(egui::Slider::new(&mut e.upscale.strength, 0.0..=1.0).text("Strength"))
                .on_hover_text("How much of Sharpsight's upscaler's detail is added to plain bicubic.");
            ui.horizontal(|ui| {
                ui.label("Supersample").on_hover_text(
                    "Also when the video's shown no bigger than it is (in a window, or 4K on a 4K \
                     screen): Sharpsight makes it twice the size, then it's scaled down to fit, as full \
                     screen does for smaller video. Cleaner, with finer detail, for about twice the GPU \
                     time at 1080p (four times 1080p's at 4K). Auto does it for video up to 1080p, \
                     either way up, and stops if the GPU can't keep up.",
                );
                for s in Supersample::ALL {
                    ui.selectable_value(&mut e.upscale.ours_supersample, s, s.label());
                }
            });
            let source = v.frame.map_or(v.video.map_or((0, 0), |i| (i.width, i.height)), |f| f.source_size);
            ours_note(ui, v, e.upscale.ours_supersample.applies(source));
        } else {
            ui.horizontal(|ui| {
                ui.label("Source type").on_hover_text(
                    "What the video is like, so VSR is tuned for it: compressed, clean (high bitrate) or \
                     streamed. Or no AI at all, to compare against.",
                );
                let text = match shown {
                    Some(f) => f.label().to_string(),
                    None => format!("Auto ({})", family.label()),
                };
                egui::ComboBox::from_id_salt("family").selected_text(text).show_ui(ui, |ui| {
                    for f in Family::ALL {
                        let on = shown.unwrap_or(Family::Auto) == f;
                        if ui.selectable_label(on, f.label()).on_hover_text(f.hint()).clicked() && !on {
                            if per_video {
                                actions.push(Action::SourceType((f != Family::Auto).then_some(f)));
                            } else {
                                e.upscale.family = f;
                            }
                        }
                    }
                });
            });
            ui.label(RichText::new(hint).weak().small());
            ui.checkbox(&mut s.source_carries_on, "Keep a type I choose for the next videos").on_hover_text(
                "Off: a source type chosen by hand is for that video only, and the rest get Auto. On: it \
                 carries on to every video after it (a playlist or a folder of the same kind), until Auto is \
                 chosen again.",
            );
            if family != Family::Bicubic {
                // Auto chooses the level (shown above).
                if !e.auto && family.levels().len() > 1 {
                    level_slider(ui, &mut e.upscale.level, family)
                        .on_hover_text("Higher levels clean up more and cost more GPU time.");
                }
                ui.add(egui::Slider::new(&mut e.upscale.strength, 0.0..=1.0).text("Strength")).on_hover_text(
                    "How much of VSR's enhancement is applied.",
                );
            }
            if family != Family::Bicubic {
                let mut on = e.upscale.blend > 0.0;
                if ui
                    .checkbox(&mut on, "Blend in Sharpsight's upscaler")
                    .on_hover_text(
                        "Mixes Sharpsight's own upscaler half and half into VSR's: the two make \
                         different mistakes, so the mix is closer to the real detail and steadier than either. \
                         VSR then makes exactly twice the video's size, and the display scales the rest. Costs \
                         a couple of milliseconds more. For Sharpsight's look alone, choose Sharpsight as the \
                         upscaler.",
                    )
                    .changed()
                {
                    e.upscale.blend = if on { crate::settings::BLEND } else { 0.0 };
                }
            }
            ui.horizontal_wrapped(|ui| {
                ui.label("Output size");
                let scale = matches!(e.output, OutputSize::Scale(_));
                ui.radio_value(&mut e.output, OutputSize::Fit, "Fit the window")
                    .on_hover_text("VSR makes frames exactly the size shown");
                ui.radio_value(&mut e.output, OutputSize::Supersample, "Supersample").on_hover_text(
                    "Shown at an in-between size (1080p on a 1440p screen), VSR makes the next whole multiple \
                     (4K), which is then shrunk to fit with a filter that keeps it clean. Often crisper than \
                     VSR at the in-between size; costs more GPU time. Up to 4K; otherwise as Fit.",
                );
                if ui
                    .radio(scale, "Multiple")
                    .on_hover_text("VSR makes a fixed multiple of the video's size; the display scales it to fit")
                    .clicked()
                    && !scale
                {
                    e.output = OutputSize::Scale(2.0);
                }
            });
            if let OutputSize::Scale(k) = &mut e.output {
                ui.add(egui::Slider::new(k, 1.0..=4.0).step_by(0.25).text("× the video's size"));
            }
            output_note(ui, v, e);
        }

        section(ui, "After upscaling", "Sharpsight");
        let recover = egui::Slider::new(&mut e.upscale.recover, 0.0..=1.0).text("Recover detail");
        if !MAC {
            ui.add_enabled(!ours && family != Family::Bicubic, recover).on_hover_text(
                "Needs RTX Video as the upscaler, on a source type other than Bicubic. Puts back fine detail and texture VSR \
                 smoothed away, taken from the video itself. Noise comes back with it, so a little (0.2 \
                 to 0.4) is usually best. Where VSR kept the detail there's nothing to put back, so \
                 edges aren't sharpened twice.",
            );
        }
        ui.add(egui::Slider::new(&mut e.sharpen, 0.0..=1.0).text("Sharpening")).on_hover_text(
            "Contrast-adaptive sharpening as the picture's drawn: fine detail more than strong edges, \
             so it adds little ringing. Nearly free, at any size.",
        );
        ui.add(egui::Slider::new(&mut e.grain, 0.0..=1.0).text("Film grain")).on_hover_text(
            "Fine grain added after upscaling, at the screen's resolution, new every frame. It gives \
             back texture to skin, fabric and foliage that compression or VSR left waxy, and hides \
             what's left of banding. 0 is none. Not in screenshots.",
        );
    });

    section(ui, "Frame generation", if s.enhance.frame_gen.ours { "Sharpsight" } else { "NVIDIA" });
    ui.add_enabled_ui(s.enhance.enabled, |ui| {
        let auto = s.enhance.auto;
        let f = &mut s.enhance.frame_gen;
        let label = if f.enabled { f.target.label() } else { "Off" };
        egui::ComboBox::from_id_salt("frame-gen")
            .selected_text(label)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut f.enabled, false, "Off");
                for t in FrameGenTarget::ALL {
                    if ui.selectable_label(f.enabled && f.target == t, t.label()).clicked() {
                        f.enabled = true;
                        f.target = t;
                    }
                }
            })
            .response
            .on_hover_text(
                "Frames made in between the video's, for smoother motion \
                 (the sound stays in sync). Up to the display's rate: 60 fps on a 120 Hz display gets one \
                 between each two, 24 on 144 Hz five, and 24 on 60 Hz a picture every refresh, so film \
                 moves evenly. 60 or 120 make no more than that, which costs less (and with variable \
                 refresh, is as even). Slowed down, it fills in the slow motion. Across a cut, none are \
                 made. Off while comparing.",
            );
        if MAC {
            f.ours = true;
        }
        if f.enabled && !MAC {
            ui.horizontal(|ui| {
                ui.label("Made by");
                ui.radio_value(&mut f.ours, false, "NVIDIA").on_hover_text(
                    "NVIDIA's Video Frame Generation (a neural network). RTX 40 series and newer; needs \
                     NVIDIA's SDK; 8- and 10-bit frames. Where it can't run, Sharpsight's is used instead, \
                     and the note below says why.",
                );
                ui.radio_value(&mut f.ours, true, "Sharpsight").on_hover_text(
                    "Sharpsight's own: the motion each way between two frames from the GPU's optical flow \
                     hardware, then both frames moved along it and blended, trusting each where the motion \
                     there agrees both ways. No network yet, so where things cross or appear it's softer \
                     than NVIDIA's. RTX 20 series and newer; needs no SDK; any frames, 16-bit HDR too.",
                );
            });
        }
        if f.enabled && !auto {
            ui.horizontal(|ui| {
                ui.label("Quality");
                for q in sharpsight_vfx::FrameGenQuality::ALL {
                    ui.radio_value(&mut f.quality, q, q.name());
                }
            })
            .response
            .on_hover_text(if MAC {
                "The motion's found once for each pair of the video's frames, by a search on the GPU: at \
                 1080p about 0.8 ms on Low, 1.8 on Medium and 3.5 on High on an M4 Pro."
            } else if f.ours {
                "The motion's found once for each pair of the video's frames (on at most 1080p): about \
                 1.5 ms on Low, 3.5 on Medium and 9 on High; each in-between then takes about 0.1 ms at \
                 1080p and 0.4 at 4K (RTX 5070 Ti)."
            } else {
                "At 4K, each in-between takes about 1.4 ms on Low, 3.5 on Medium and 15 on High (RTX 5070 Ti)."
            });
        }
        if let Some(note) = v.frame.and_then(|i| i.framegen.as_deref()) {
            ui.label(RichText::new(note).weak());
        }
    });

    ui.add_space(6.0);
    ui.label(RichText::new("Compare").strong());
    ui.checkbox(&mut s.compare, "Before / after (C)").on_hover_text(
        "The original, as an ordinary player scales it, left of the line; enhanced right of it. Drag the line on the video.",
    );
}

/// A group of the enhancement panel's controls: its name, and whose they are (NVIDIA's
/// SDK or Sharpsight's own).
fn section(ui: &mut Ui, title: &str, by: &str) {
    ui.add_space(6.0);
    who(ui, title, by);
}

fn who(ui: &mut Ui, title: &str, by: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(title).strong());
        ui.label(RichText::new(format!("· {by}")).weak());
    });
}

/// The profiles: which is in use, and making, renaming and deleting them.
/// What a profile's settings come to, in a line: "VSR Auto Ultra, sharpen 0.78,
/// Supersample, frame generation High".
fn look_summary(e: &Enhance) -> String {
    if !e.enabled {
        return "Enhancement off".into();
    }
    let mut parts = Vec::new();
    let mut u = e.upscale;
    u.for_engine();
    let level = if e.auto { "Auto".to_string() } else { u.family.level_name(u.level).to_string() };
    parts.push(match u.family {
        Family::Bicubic => "no VSR".to_string(),
        Family::Sharpsight if u.ours_supersample == Supersample::On => {
            format!("Sharpsight upscaler {level}, supersampled")
        }
        Family::Sharpsight => format!("Sharpsight upscaler {level}"),
        Family::Auto => format!("VSR {level}"),
        f => format!("VSR {} {level}", f.label()),
    });
    match e.restore.kind {
        RestoreKind::Off => {}
        k => parts.push(format!(
            "{} {}",
            if k == RestoreKind::Denoise { "denoise" } else { "deblur" },
            Family::Standard.level_name(e.restore.level)
        )),
    }
    if e.upscale.blend > 0.0 && !matches!(u.family, Family::Bicubic | Family::Sharpsight) {
        parts.push("Sharpsight blend".into());
    }
    for (name, v) in [
        ("sharpen", e.sharpen),
        ("recover", e.upscale.recover),
        ("deband", e.deband),
        ("denoise", e.denoise),
        ("steady", e.steady),
        ("motion deblur", e.motion_deblur),
        ("skin", e.skin),
        ("grain", e.grain),
    ] {
        if v > 0.0 {
            parts.push(format!("{name} {v:.2}"));
        }
    }
    if u.family != Family::Sharpsight {
        parts.push(match e.output {
            OutputSize::Fit => "fit".into(),
            OutputSize::Supersample => "supersample".into(),
            OutputSize::Scale(k) => format!("{k}×"),
        });
    }
    if e.frame_gen.enabled {
        let who = if e.frame_gen.ours { "Sharpsight's " } else { "" };
        parts.push(format!("{who}frame generation {}", e.frame_gen.quality.name()));
    }
    if e.hdr.enabled && !MAC {
        parts.push(if e.hdr.ours { "Sharpsight's HDR" } else { "RTX HDR" }.into());
    }
    parts.join(", ")
}

fn profiles(ui: &mut Ui, s: &Settings, st: &mut PanelState, actions: &mut Vec<Action>) {
    let changed = s.profile_changed();
    // Asking about changes not saved only while there are some (Save or Revert up top
    // answers it too).
    if !changed {
        st.switching = None;
    }
    ui.horizontal(|ui| {
        ui.label("Profile").on_hover_text(
            "A profile keeps the enhancement, deinterlacing, HDR and black-bar settings. Changes apply at \
             once, and are kept in the profile when you press Save (Revert goes back to as it was saved). \
             Each video remembers the profile it was played with, and a new one gets the last one used.",
        );
        let text = if changed { format!("{} (changed)", s.profile) } else { s.profile.clone() };
        egui::ComboBox::from_id_salt("profile").selected_text(text).show_ui(ui, |ui| {
            for p in &s.profiles {
                if ui.selectable_label(p.name == s.profile, &p.name).clicked() && p.name != s.profile {
                    if changed {
                        st.switching = Some(p.name.clone());
                    } else {
                        actions.push(Action::Profile(p.name.clone()));
                    }
                    st.deleting = false;
                }
            }
        });
        if ui
            .add_enabled(changed, egui::Button::new("Save").small())
            .on_hover_text("Keeps the changes in this profile")
            .clicked()
        {
            actions.push(Action::SaveProfile);
        }
        if ui
            .add_enabled(changed, egui::Button::new("Revert").small())
            .on_hover_text("Back to the profile as it was saved")
            .clicked()
        {
            actions.push(Action::RevertProfile);
        }
    });
    ui.horizontal(|ui| {
        if ui
            .small_button("New")
            .on_hover_text("A new profile with the settings as they are now (this one stays as it was saved)")
            .clicked()
        {
            (st.profile_name, st.renaming, st.deleting, st.switching) = (Some(String::new()), false, false, None);
        }
        if ui.small_button("Rename").clicked() {
            (st.profile_name, st.renaming, st.deleting, st.switching) = (Some(s.profile.clone()), true, false, None);
        }
        if ui.add_enabled(s.profiles.len() > 1, egui::Button::new("Delete").small()).clicked() {
            (st.profile_name, st.deleting, st.switching) = (None, true, None);
        }
    });
    ui.label(RichText::new(look_summary(&s.enhance)).weak()).on_hover_text("What this profile's settings come to");
    if let Some(to) = st.switching.clone() {
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} has changes not saved.", s.profile)).color(AMBER));
            if ui.small_button("Save, then switch").clicked() {
                actions.push(Action::SaveProfile);
                actions.push(Action::Profile(to.clone()));
                st.switching = None;
            }
            if ui.small_button("Switch without saving").clicked() {
                actions.push(Action::Profile(to.clone()));
                st.switching = None;
            }
            if ui.small_button("Cancel").clicked() {
                st.switching = None;
            }
        });
    }
    if st.deleting {
        ui.horizontal(|ui| {
            ui.label(format!("Delete \"{}\"?", s.profile));
            if ui.small_button("Delete").clicked() {
                actions.push(Action::DeleteProfile);
                st.deleting = false;
            }
            if ui.small_button("Keep").clicked() {
                st.deleting = false;
            }
        });
    }
    let renaming = st.renaming;
    if let Some(name) = &mut st.profile_name {
        let mut done = false;
        ui.horizontal(|ui| {
            let edit = ui.add(egui::TextEdit::singleline(name).hint_text("Name").desired_width(140.0));
            let typed = name.trim().to_string();
            let taken = s.profiles.iter().any(|p| p.name == typed);
            let ok = !typed.is_empty() && !taken;
            let go = ui.add_enabled(ok, egui::Button::new(if renaming { "Rename" } else { "Make" }).small()).clicked()
                || (ok && edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
            if go {
                actions.push(if renaming { Action::RenameProfile(typed) } else { Action::NewProfile(typed) });
                done = true;
            }
            if ui.small_button("Cancel").clicked() {
                done = true;
            }
            if taken && !(renaming && name.trim() == s.profile) {
                ui.label(RichText::new("taken").weak());
            }
        });
        if done {
            st.profile_name = None;
        }
    }
}

/// The built-in presets: starting points, applied to the profile in use.
fn presets(ui: &mut Ui, e: &mut Enhance) {
    let builtin = builtin_presets();
    let current = builtin.iter().find(|p| p.enhance.same_as(e)).map(|p| p.name.clone());
    ui.horizontal(|ui| {
        ui.label("Preset")
            .on_hover_text("Starting points: picking one changes the settings (Save keeps them in the profile).");
        egui::ComboBox::from_id_salt("preset").selected_text(current.as_deref().unwrap_or("Custom")).show_ui(
            ui,
            |ui| {
                for p in &builtin {
                    if ui.selectable_label(current.as_deref() == Some(&p.name), &p.name).clicked() {
                        let (enabled, hdr, frame_gen, auto) = (e.enabled, e.hdr, e.frame_gen, e.auto);
                        *e = p.enhance.clone();
                        (e.enabled, e.hdr, e.frame_gen, e.auto) = (enabled, hdr, frame_gen, auto);
                    }
                }
            },
        );
    });
}

/// The playlist drawer: buttons to fill it and play it, and its entries, dragged by their
/// handles to reorder.
pub fn playlist(ui: &mut Ui, v: &View, s: &mut Settings, st: &mut PanelState, actions: &mut Vec<Action>) {
    ui.heading("Playlist");
    let any = !s.playlist.is_empty();
    ui.horizontal_wrapped(|ui| {
        if ui
            .add_enabled(any, egui::Button::new(if v.list_playing { "Play all again" } else { "Play all" }))
            .on_hover_text("Play the list from the top, each video after the last")
            .clicked()
        {
            actions.push(Action::PlayEntry(0, true));
        }
        if ui.button("Add…").on_hover_text("Add videos, or a playlist's videos, to the end").clicked() {
            actions.push(Action::AddToList);
        }
        if ui.button("Add folder…").on_hover_text("Add the videos in a folder, by name").clicked() {
            actions.push(Action::AddFolderToList);
        }
        if v.video.is_some()
            && v.list_current.is_none()
            && ui.button("Add this video").on_hover_text("Add the video that's open to the end").clicked()
        {
            actions.push(Action::AddOpenToList);
        }
    });
    ui.horizontal_wrapped(|ui| {
        if ui.button("Open…").on_hover_text("Replace the list with a playlist file's (.m3u8 or .m3u)").clicked() {
            actions.push(Action::OpenList);
        }
        if ui
            .add_enabled(any, egui::Button::new("Save…"))
            .on_hover_text("Save the list as a playlist file (.m3u8), for here or other players")
            .clicked()
        {
            actions.push(Action::SaveList);
        }
        if ui.add_enabled(any, egui::Button::new("Clear")).clicked() {
            actions.push(Action::ClearList);
        }
    });
    ui.separator();
    if !any {
        ui.label(RichText::new("Add videos, or drop them here.").weak());
        return;
    }
    let accent = ui.visuals().selection.stroke.color;
    let mut rows: Vec<egui::Rect> = Vec::with_capacity(s.playlist.len());
    egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
        for (i, p) in s.playlist.iter().enumerate() {
            let path = std::path::Path::new(p);
            let name = path.file_name().map_or(p.clone(), |n| n.to_string_lossy().into_owned());
            let playing = v.list_current == Some(i);
            let behind = ui.painter().add(egui::Shape::Noop);
            let row = ui.horizontal(|ui| {
                let handle =
                    icon(ui, Icon::Handle).on_hover_cursor(egui::CursorIcon::Grab).on_hover_text("Drag to move it");
                if handle.drag_started() {
                    st.list_drag = Some(i);
                }
                if icon(ui, Icon::Play).on_hover_text("Play just this one").clicked() {
                    actions.push(Action::PlayEntry(i, false));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon(ui, Icon::Remove).on_hover_text("Take it off the list").clicked() {
                        actions.push(Action::RemoveEntry(i));
                    }
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        let text = if playing { RichText::new(name).strong() } else { RichText::new(name) };
                        let label = ui
                            .add(egui::Label::new(text).truncate().sense(egui::Sense::click()))
                            .on_hover_text(format!("{p}\nDouble-click to play the list from here"));
                        if label.double_clicked() {
                            actions.push(Action::PlayEntry(i, true));
                        }
                    });
                });
            });
            if playing {
                let fill = ui.visuals().selection.bg_fill.gamma_multiply(0.6);
                ui.painter().set(behind, egui::epaint::RectShape::filled(row.response.rect.expand(1.0), 3.0, fill));
            }
            rows.push(row.response.rect);
        }
        // Being dragged: a line where it'd go, and moved there when it's let go.
        if let Some(from) = st.list_drag {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            let to = ui
                .ctx()
                .pointer_latest_pos()
                .map(|p| rows.iter().position(|r| p.y < r.center().y).unwrap_or(rows.len()));
            if let (Some(to), Some(first), Some(last)) = (to, rows.first(), rows.last()) {
                let y = rows.get(to).map_or(last.bottom(), |r| r.top());
                ui.painter().hline(first.x_range(), y, egui::Stroke::new(2.0, accent));
                if !ui.input(|i| i.pointer.any_down()) {
                    if to != from && to != from + 1 {
                        actions.push(Action::MoveEntry(from, to));
                    }
                    st.list_drag = None;
                }
            }
            if !ui.input(|i| i.pointer.any_down()) {
                st.list_drag = None;
            }
        }
    });
    ui.add_space(4.0);
    ui.label(
        RichText::new(format!(
            "Double-click one to play on from it. {} and {} for the next and the one before.",
            s.shortcuts.keys_for(Act::NextInList).first().map_or("", |k| k.as_str()),
            s.shortcuts.keys_for(Act::PreviousInList).first().map_or("", |k| k.as_str())
        ))
        .weak()
        .small(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn controls_fold_as_the_window_narrows() {
        // Every button 60 wide, the play button 30, the time 120: the row's 11 x 60.
        let w = |i: Item| match i {
            Item::Play => 30.0,
            Item::Time => 120.0,
            _ => 60.0,
        };
        // Room for it all and a seek bar: one row, nothing folded.
        assert_eq!(fit(30.0 + 120.0 + 660.0 + LEAST_SEEK, w), Fit { two_rows: false, folded: 0 });
        // Not quite: the seek bar on its own row, the buttons all there below it.
        assert_eq!(fit(1000.0, w), Fit { two_rows: true, folded: 0 });
        // Narrower: the least used into More (four out, More in: 30 + 7 x 60 + 60).
        assert_eq!(fit(510.0, w), Fit { two_rows: true, folded: 1 });
        assert_eq!(fit(509.0, w), Fit { two_rows: true, folded: 2 });
        // However narrow, no more than everything folded.
        assert_eq!(fit(50.0, w), Fit { two_rows: true, folded: FOLDS.len() });
        let all = Fit { two_rows: true, folded: FOLDS.len() };
        let left: Vec<Item> = ROW.iter().copied().filter(|&i| all.shows(i)).collect();
        assert_eq!(left, vec![Item::Fullscreen, Item::Sound]);
    }
}
