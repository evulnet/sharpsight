//! The player window: winit's events, the engine's frames, egui's controls, and drawing.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::audio::Audio;
use crate::engine::{self, Command, EngineEvent, FrameInfo};
use crate::panel::{self, Action, PanelState};
use crate::player::Player;
use crate::render::{Display, Frame, Rect};
use crate::settings::{Enhance, Settings};
use crate::source::{Source, VideoInfo, ffmpeg::FfmpegSource};
use crate::stats::Stats;
use crate::subs::Subs;
use crate::tracks::Tracks;

#[derive(Debug, Clone)]
pub enum Wake {
    /// The engine has something.
    Engine,
    /// Setup finished (or failed).
    Setup,
}

/// How long the video's size has to stay put before VSR's rebuilt for it.
const TARGET_SETTLE: std::time::Duration = std::time::Duration::from_millis(150);

pub fn run(file: Option<PathBuf>) -> Result<()> {
    let event_loop = EventLoop::<Wake>::with_user_event().build()?;
    let proxy = event_loop.create_proxy();
    let mut app = App { file, proxy, ui: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}

struct App {
    file: Option<PathBuf>,
    proxy: EventLoopProxy<Wake>,
    ui: Option<Ui>,
}

/// An open video.
struct Media {
    /// Stopped first (it reads the demuxer the engine's source owns too).
    audio: Option<Audio>,
    engine: engine::Handle,
    player: Player,
    info: VideoInfo,
    frame: Option<FrameInfo>,
    path: PathBuf,
    tracks: Tracks,
    /// Indexes into `tracks.audio` and `tracks.subtitles`.
    audio_track: Option<usize>,
    sub_track: Option<usize>,
    /// The second subtitles, shown at the top.
    sub2_track: Option<usize>,
    subs: Subs,
}

/// Where the UI runs: a window, or (for checks without a screen) an offscreen picture.
pub enum Host {
    Window { window: Arc<Window>, egui_winit: Box<egui_winit::State>, proxy: EventLoopProxy<Wake> },
    Headless { size: (u32, u32), events: Vec<egui::Event>, started: Instant, fullscreen: bool },
}

impl Host {
    fn request_redraw(&self) {
        if let Host::Window { window, .. } = self {
            window.request_redraw();
        }
    }

    fn wake(&self) -> Arc<dyn Fn(Wake) + Send + Sync> {
        match self {
            Host::Window { proxy, .. } => {
                let proxy = proxy.clone();
                Arc::new(move |w| {
                    let _ = proxy.send_event(w);
                })
            }
            Host::Headless { .. } => Arc::new(|_| {}),
        }
    }

    fn set_title(&self, t: &str) {
        if let Host::Window { window, .. } = self {
            window.set_title(t);
        }
    }

    fn fullscreen(&self) -> bool {
        match self {
            Host::Window { window, .. } => window.fullscreen().is_some(),
            Host::Headless { fullscreen, .. } => *fullscreen,
        }
    }

    fn set_fullscreen(&mut self, on: bool) {
        match self {
            Host::Window { window, .. } => window.set_fullscreen(on.then_some(Fullscreen::Borderless(None))),
            Host::Headless { fullscreen, .. } => *fullscreen = on,
        }
    }

    fn take_input(&mut self) -> egui::RawInput {
        match self {
            Host::Window { window, egui_winit, .. } => egui_winit.take_egui_input(window),
            Host::Headless { size, events, started, .. } => egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.0 as f32, size.1 as f32),
                )),
                time: Some(started.elapsed().as_secs_f64()),
                events: std::mem::take(events),
                ..Default::default()
            },
        }
    }

    fn platform_output(&mut self, out: egui::PlatformOutput) {
        if let Host::Window { window, egui_winit, .. } = self {
            egui_winit.handle_platform_output(window, out);
        }
    }
}

pub struct Ui {
    host: Host,
    display: Display,
    egui: egui::Context,
    settings: Settings,
    panel: PanelState,
    media: Option<Media>,
    stats: Stats,
    error: Option<String>,
    setup: Arc<Mutex<Option<String>>>,
    /// The rectangle the video's drawn in, in physical pixels.
    rect: Rect,
    /// What the engine was last told, to send only changes.
    sent_enhance: Option<Enhance>,
    sent_deint: Option<crate::settings::Deinterlace>,
    sent_target: (u32, u32),
    sent_compare: bool,
    /// The wipe line, as a fraction across the video.
    wipe: f32,
    last_save: Instant,
    /// No sound at all (checks without a screen).
    audio_off: bool,
    /// Sound muted whatever the settings say (SHARPSIGHT_MUTE=1).
    force_mute: bool,
    /// A new video size waiting to settle before it's sent.
    pending_target: Option<((u32, u32), Instant)>,
    /// The display, as last looked at, and how HDR's to be shown on it.
    screen: engine::Screen,
    display_state: panel::DisplayState,
    sent_screen: Option<engine::Screen>,
    screen_checked: Option<Instant>,
}

impl ApplicationHandler<Wake> for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.ui.is_some() {
            return;
        }
        match Ui::new(el, self.proxy.clone()) {
            Ok(mut ui) => {
                if let Some(f) = self.file.take() {
                    ui.open(&f);
                }
                self.ui = Some(ui);
            }
            Err(e) => {
                log::error!("{e:#}");
                el.exit();
            }
        }
    }

    fn user_event(&mut self, _: &ActiveEventLoop, w: Wake) {
        if let Some(ui) = &mut self.ui {
            if let Wake::Setup = w
                && let Some(m) = &ui.media
            {
                m.engine.send(Command::RetrySdk);
                ui.refresh();
            }
            ui.host.request_redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(ui) = &mut self.ui else { return };
        let response = {
            let Host::Window { window, egui_winit, .. } = &mut ui.host else { return };
            egui_winit.on_window_event(window, &event)
        };
        if response.repaint {
            ui.host.request_redraw();
        }
        match event {
            WindowEvent::CloseRequested => {
                ui.settings.save();
                // Stops the engine before the window goes.
                ui.media = None;
                el.exit();
            }
            WindowEvent::Resized(size) => {
                ui.display.resize(size.width, size.height);
                ui.host.request_redraw();
            }
            WindowEvent::DroppedFile(path) => {
                ui.open(&path);
            }
            WindowEvent::KeyboardInput { event, .. } if !response.consumed && !ui.egui.egui_wants_keyboard_input() => {
                ui.key(&event);
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = ui.redraw() {
                    log::error!("{e:#}");
                    ui.error = Some(format!("{e:#}"));
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let Some(ui) = &mut self.ui else { return };
        // Playing: draw every refresh (presenting waits for vsync).
        if ui.media.as_ref().is_some_and(|m| m.player.playing) {
            ui.host.request_redraw();
        }
        el.set_control_flow(ControlFlow::Wait);
    }
}

impl Ui {
    fn new(el: &ActiveEventLoop, proxy: EventLoopProxy<Wake>) -> Result<Self> {
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("Sharpsight")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0))
                    .with_min_inner_size(winit::dpi::LogicalSize::new(480.0, 300.0)),
            )?,
        );
        let display = Display::new(Some(window.clone()), (0, 0))?;
        let egui = egui::Context::default();
        let egui_winit = egui_winit::State::new(
            egui.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(display.max_texture_side()),
        );
        let host = Host::Window { window, egui_winit: Box::new(egui_winit), proxy };
        Ok(Self::with(host, display, egui, Settings::load()))
    }

    /// A UI drawn offscreen at `size`, for checks without a screen.
    pub fn headless(size: (u32, u32), settings: Settings) -> Result<Self> {
        let display = Display::new(None, size)?;
        let host = Host::Headless { size, events: Vec::new(), started: Instant::now(), fullscreen: false };
        Ok(Self::with(host, display, egui::Context::default(), settings))
    }

    fn with(host: Host, display: Display, egui: egui::Context, settings: Settings) -> Self {
        egui.set_visuals(egui::Visuals::dark());
        Self {
            host,
            display,
            egui,
            settings,
            panel: PanelState::default(),
            media: None,
            stats: Stats::default(),
            error: None,
            setup: Arc::new(Mutex::new(None)),
            rect: Rect::default(),
            sent_enhance: None,
            sent_deint: None,
            sent_target: (0, 0),
            sent_compare: false,
            wipe: 0.5,
            last_save: Instant::now(),
            pending_target: None,
            screen: engine::Screen::default(),
            display_state: panel::DisplayState::default(),
            sent_screen: None,
            screen_checked: None,
            audio_off: false,
            force_mute: std::env::var_os("SHARPSIGHT_MUTE").is_some_and(|v| v == "1"),
        }
    }

    pub fn open(&mut self, path: &Path) {
        // The old engine stops before the new one starts (they share the GPU).
        self.media = None;
        self.display.clear_video();
        self.display.set_subtitles(&[]);
        self.error = None;
        let (source, audio, tracks, audio_track, sub_track): (Box<dyn Source>, _, _, _, _) = match FfmpegSource::open(
            path,
        ) {
            Ok((s, demuxer)) => {
                let tracks = Tracks::new(demuxer.info(), path, s.start_time());
                let folder = self.settings.folder_choice(path);
                let audio_track = tracks.choose_audio(&self.settings.audio_languages, folder);
                let audio_lang = audio_track.and_then(|i| tracks.audio[i].language.as_ref());
                let sub_track = tracks.choose_subtitles(
                    &self.settings.subtitle_languages,
                    self.settings.subtitle_mode,
                    audio_lang,
                    folder,
                );
                log::debug!(
                    "tracks: {} audio, {} subtitles, {} chapters; playing audio {audio_track:?}, subtitles {sub_track:?}",
                    tracks.audio.len(),
                    tracks.subtitles.len(),
                    tracks.chapters.len()
                );
                let stream = audio_track.and_then(|i| tracks.audio[i].stream());
                let video = s.info();
                let mut subs = Subs::new(demuxer.clone(), s.start_time(), (video.width, video.height));
                subs.show(sub_track.map(|i| &tracks.subtitles[i]), false, &self.settings.subtitles);
                let audio = if self.audio_off {
                    None
                } else {
                    let opts = sharpsight_audio::Options {
                        volume: self.settings.volume,
                        muted: self.settings.muted || self.force_mute,
                        ..Default::default()
                    };
                    Audio::start(demuxer, stream, s.start_time(), opts).unwrap_or_else(|e| {
                        log::warn!("no sound: {e:#}");
                        None
                    })
                };
                (Box::new(s), audio, tracks, audio_track, (sub_track, subs))
            }
            Err(e) => {
                self.error = Some(format!("Couldn't open {}: {e:#}", path.display()));
                self.host.request_redraw();
                return;
            }
        };
        let (sub_track, subs) = sub_track;
        let info = source.info();
        let wake = self.host.wake();
        // The size it's shown at is sent once it's laid out, on the next redraw.
        let engine = engine::start(source, self.settings.enhance.clone(), None, move || wake(Wake::Engine));
        engine.send(Command::Compare(self.settings.compare));
        engine.send(Command::Deinterlace(self.settings.deinterlace));
        self.sent_deint = Some(self.settings.deinterlace);
        self.check_screen(true);
        engine.send(Command::Screen(self.screen));
        self.sent_screen = Some(self.screen);
        // Serial 0, waiting for the engine's first frame.
        let mut player = Player::new(info.fps);
        player.playing = true;
        player.clock.run(true);
        engine.send(Command::Play(true));
        self.sent_enhance = Some(self.settings.enhance.clone());
        self.sent_target = (0, 0);
        self.pending_target = None;
        self.sent_compare = self.settings.compare;
        self.stats = Stats::default();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.host.set_title(&format!("{name} - Sharpsight"));
        self.media = Some(Media {
            audio,
            engine,
            player,
            info,
            frame: None,
            path: path.to_path_buf(),
            tracks,
            audio_track,
            sub_track,
            sub2_track: None,
            subs,
        });
        self.host.request_redraw();
    }

    /// Plays audio track `track` (an index into the tracks; None: silence), remembering
    /// its language for the folder when `by_hand`.
    fn select_audio(&mut self, track: Option<usize>, by_hand: bool) {
        let Some(m) = &mut self.media else { return };
        let track = track.filter(|&i| i < m.tracks.audio.len());
        m.audio_track = track;
        let at = m.player.position();
        let t = track.map(|i| &m.tracks.audio[i]);
        if let Some(a) = &mut m.audio {
            a.select(t.and_then(|t| t.stream()), at);
        }
        if by_hand && let Some(l) = t.and_then(|t| t.language.as_ref()) {
            self.settings.remember(&m.path, Some(l.code.to_string()), None);
        }
    }

    /// Shows subtitle track `track` (None: none), remembering the choice for the folder.
    fn select_subtitles(&mut self, track: Option<usize>, by_hand: bool) {
        let Some(m) = &mut self.media else { return };
        let track = track.filter(|&i| i < m.tracks.subtitles.len());
        m.sub_track = track;
        m.subs.show(track.map(|i| &m.tracks.subtitles[i]), false, &self.settings.subtitles);
        if by_hand {
            let lang = match track {
                None => Some("off".to_string()),
                Some(i) => m.tracks.subtitles[i].language.as_ref().map(|l| l.code.to_string()),
            };
            if lang.is_some() {
                self.settings.remember(&m.path, None, lang);
            }
        }
    }

    /// Shows subtitle track `track` at the top as well (None: no second subtitles).
    fn select_second_subtitles(&mut self, track: Option<usize>) {
        let Some(m) = &mut self.media else { return };
        let track = track.filter(|&i| i < m.tracks.subtitles.len());
        m.sub2_track = track;
        m.subs.show(track.map(|i| &m.tracks.subtitles[i]), true, &self.settings.subtitles);
    }

    /// The next track along (wrapping, through "none" for subtitles).
    fn cycle(current: Option<usize>, count: usize, with_none: bool) -> Option<usize> {
        if count == 0 {
            return None;
        }
        match current {
            Some(i) if i + 1 < count => Some(i + 1),
            Some(_) if with_none => None,
            _ => Some(0),
        }
    }

    /// Goes to the next chapter, or back to this one's start (or the previous, if it's
    /// only just started).
    fn chapter(&mut self, forward: bool) {
        let Some(m) = &self.media else { return };
        let pos = m.player.position();
        let ch = &m.tracks.chapters;
        let target = if forward {
            ch.iter().find(|c| c.start > pos + 0.5).map(|c| c.start)
        } else {
            ch.iter().rev().find(|c| c.start < pos - 2.0).map(|c| c.start).or(Some(0.0))
        };
        if let Some(t) = target {
            self.seek(t);
        }
    }

    fn toggle_play(&mut self) {
        let Some(m) = &mut self.media else { return };
        if m.player.finished() {
            let serial = m.player.restart().0;
            m.engine.send(Command::Seek { secs: 0.0, serial });
        }
        m.player.playing = !m.player.playing;
        m.player.resumed = m.player.playing;
        m.player.clock.run(m.player.playing);
        m.engine.send(Command::Play(m.player.playing));
        if let Some(a) = &m.audio {
            a.output().set_playing(m.player.playing && !m.player.awaiting());
        }
    }

    fn seek(&mut self, secs: f64) {
        let Some(m) = &mut self.media else { return };
        let secs = secs.clamp(0.0, m.info.duration.unwrap_or(f64::MAX).max(0.0));
        let (serial, stale) = m.player.restart();
        for o in stale {
            let _ = m.engine.free.send(o.slot);
        }
        m.player.clock.set(secs);
        m.engine.send(Command::Seek { secs, serial });
        if let Some(a) = &m.audio {
            a.seeked();
        }
        self.host.request_redraw();
    }

    /// While paused, shows the current picture again with the latest settings.
    fn refresh(&mut self) {
        let Some(m) = &mut self.media else { return };
        if m.player.playing {
            return;
        }
        let Some(pts) = m.player.current.as_ref().map(|c| c.pts) else { return };
        let (serial, stale) = m.player.restart();
        for o in stale {
            let _ = m.engine.free.send(o.slot);
        }
        m.engine.send(Command::Refresh { pts, serial });
    }

    fn toggle_fullscreen(&mut self) {
        let full = self.host.fullscreen();
        self.host.set_fullscreen(!full);
    }

    fn open_dialog(&mut self) {
        let picked = rfd::FileDialog::new()
            .set_title("Open a video")
            .add_filter(
                "Videos",
                &[
                    "mkv", "mp4", "m4v", "mov", "avi", "webm", "ts", "m2ts", "mts", "wmv", "flv", "mpg", "mpeg", "vob",
                    "ogv", "3gp",
                ],
            )
            .add_filter("All files", &["*"])
            .pick_file();
        if let Some(p) = picked {
            self.open(&p);
        }
    }

    fn setup_vsr(&mut self) {
        let status = self.setup.clone();
        let wake = self.host.wake();
        *status.lock().unwrap() = Some("Starting the download…".into());
        std::thread::spawn(move || {
            let say = |s: &str| {
                *status.lock().unwrap() = Some(s.to_string());
                wake(Wake::Engine);
            };
            let result = sharpsight_vfx::setup::install(&say);
            *status.lock().unwrap() = match result {
                Ok(_) => None,
                Err(e) => Some(format!("Setup failed: {e:#}")),
            };
            wake(Wake::Setup);
        });
    }

    fn key(&mut self, e: &KeyEvent) {
        if e.state != ElementState::Pressed {
            return;
        }
        let ctrl = self.egui.input(|i| i.modifiers.command);
        match &e.logical_key {
            Key::Named(NamedKey::Space) => self.toggle_play(),
            Key::Named(NamedKey::ArrowLeft) => {
                let p = self.position();
                self.seek(p - if ctrl { 30.0 } else { 5.0 });
            }
            Key::Named(NamedKey::ArrowRight) => {
                let p = self.position();
                self.seek(p + if ctrl { 30.0 } else { 5.0 });
            }
            Key::Named(NamedKey::F11) => self.toggle_fullscreen(),
            Key::Named(NamedKey::Escape) if self.host.fullscreen() => self.toggle_fullscreen(),
            Key::Named(NamedKey::Tab) => self.settings.show_panel = !self.settings.show_panel,
            Key::Character(c) => match c.to_lowercase().as_str() {
                "f" => self.toggle_fullscreen(),
                "e" => self.settings.enhance.enabled = !self.settings.enhance.enabled,
                "c" => self.settings.compare = !self.settings.compare,
                "o" if ctrl => self.open_dialog(),
                "a" => {
                    let next = self.media.as_ref().map(|m| Self::cycle(m.audio_track, m.tracks.audio.len(), false));
                    if let Some(n) = next {
                        self.select_audio(n, true);
                    }
                }
                "s" => {
                    let next = self.media.as_ref().map(|m| Self::cycle(m.sub_track, m.tracks.subtitles.len(), true));
                    if let Some(n) = next {
                        self.select_subtitles(n, true);
                    }
                }
                "m" => self.settings.muted = !self.settings.muted,
                // Subtitles earlier and later.
                "z" => self.settings.subtitles.delay = ((self.settings.subtitles.delay - 0.1) * 10.0).round() / 10.0,
                "x" => self.settings.subtitles.delay = ((self.settings.subtitles.delay + 0.1) * 10.0).round() / 10.0,
                _ => {}
            },
            Key::Named(NamedKey::ArrowUp) => self.settings.volume = (self.settings.volume + 0.05).min(2.0),
            Key::Named(NamedKey::ArrowDown) => self.settings.volume = (self.settings.volume - 0.05).max(0.0),
            Key::Named(NamedKey::PageDown) => self.chapter(true),
            Key::Named(NamedKey::PageUp) => self.chapter(false),
            _ => {}
        }
        self.host.request_redraw();
    }

    fn position(&self) -> f64 {
        self.media.as_ref().map_or(0.0, |m| m.player.position())
    }

    /// Takes what the engine has made, and puts what's due on screen.
    fn take_frames(&mut self) {
        let Some(m) = &mut self.media else { return };
        while let Ok(ev) = m.engine.events.try_recv() {
            match ev {
                EngineEvent::Frame(out) => {
                    self.stats.processed(out.info.stages);
                    m.frame = Some(out.info.clone());
                    if let Some(stale) = m.player.push(*out) {
                        let _ = m.engine.free.send(stale.slot);
                    }
                }
                EngineEvent::End { serial } => m.player.end(serial),
                EngineEvent::Error(e) => self.error = Some(e),
            }
        }
        // The sound's the clock, while there's some to go by.
        if m.player.playing
            && !m.player.awaiting()
            && let Some(p) = m.audio.as_ref().and_then(|a| a.position())
        {
            m.player.clock.set(p);
        }
        let tick = m.player.tick();
        if let Some(a) = &m.audio {
            a.output().set_volume(self.settings.volume);
            a.output().set_muted(self.settings.muted || self.force_mute);
            // Held till the picture's there (after opening or a seek).
            a.output().set_playing(m.player.playing && !m.player.awaiting());
        }
        if tick.dropped + tick.late > 0 {
            log::debug!(
                "dropped {} late {} at {:.3} (clock from {})",
                tick.dropped,
                tick.late,
                m.player.position(),
                if m.audio.as_ref().is_some_and(|a| a.position().is_some()) { "sound" } else { "wall" }
            );
        }
        self.stats.dropped += tick.dropped;
        self.stats.late += tick.late;
        for o in tick.done {
            let _ = m.engine.free.send(o.slot);
        }
        if tick.show
            && let Some(cur) = &mut m.player.current
        {
            if let Some(enhanced) = &cur.slot.enhanced {
                self.display.upload(enhanced, cur.slot.source.as_ref());
            }
            // Uploaded: the memory can be filled again.
            let _ = m.engine.free.send(std::mem::take(&mut cur.slot));
            if m.player.playing {
                self.stats.shown();
            }
        }
        if m.player.playing && m.player.finished() {
            m.player.playing = false;
            m.player.clock.run(false);
            m.engine.send(Command::Play(false));
        }
    }

    pub fn redraw(&mut self) -> Result<()> {
        let started = Instant::now();
        self.take_frames();

        let raw = self.host.take_input();
        let mut actions = Vec::new();
        let summary = self.stats.summary();
        let setup = self.setup.lock().unwrap().clone();
        let fullscreen = self.host.fullscreen();
        let mut central = egui::Rect::NOTHING;
        let mut wipe_drag: Option<f32> = None;
        let mut double_clicked = false;
        let video_aspect = self.media.as_ref().map(|m| m.info.aspect as f32);
        let output = {
            let view = panel::View {
                video: self.media.as_ref().map(|m| &m.info),
                frame: self.media.as_ref().and_then(|m| m.frame.as_ref()),
                summary: &summary,
                dropped: self.stats.dropped,
                late: self.stats.late,
                playing: self.media.as_ref().is_some_and(|m| m.player.playing),
                position: self.position(),
                error: self.error.as_deref(),
                setup: setup.as_deref(),
                fullscreen,
                tracks: self.media.as_ref().map(|m| &m.tracks),
                audio_track: self.media.as_ref().and_then(|m| m.audio_track),
                sub_track: self.media.as_ref().and_then(|m| m.sub_track),
                sub2_track: self.media.as_ref().and_then(|m| m.sub2_track),
                subs_error: self.media.as_ref().and_then(|m| m.subs.error.as_deref()),
                subs_ms: self.media.as_ref().filter(|m| m.subs.showing()).map(|m| m.subs.draw_ms),
                has_sound: self.media.as_ref().is_some_and(|m| m.audio.is_some()),
                display: self.display_state,
            };
            let settings = &mut self.settings;
            let state = &mut self.panel;
            let wipe = self.wipe;
            let compare = settings.compare;
            let enhanced = view.frame.is_some_and(|f| f.enhanced);
            self.egui.run_ui(raw, |ui| {
                egui::Panel::bottom("controls").show(ui, |ui| {
                    panel::controls(ui, &view, settings, state, &mut actions);
                });
                if settings.show_panel {
                    egui::Panel::right("enhance").default_size(340.0).resizable(true).show(ui, |ui| {
                        panel::enhance(ui, &view, settings, state, &mut actions);
                    });
                }
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
                    central = ui.max_rect();
                    let r = ui.allocate_rect(central, egui::Sense::click_and_drag());
                    double_clicked = r.double_clicked();
                    if r.clicked() && !compare {
                        actions.push(Action::TogglePlay);
                    }
                    if compare && let Some(aspect) = video_aspect {
                        let fit = egui_fit(central, aspect);
                        let x = fit.left() + fit.width() * wipe;
                        let near = r.hover_pos().is_some_and(|p| (p.x - x).abs() < 12.0);
                        if near || r.dragged() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        }
                        if (r.dragged() || r.clicked())
                            && let Some(p) = r.interact_pointer_pos()
                        {
                            wipe_drag = Some(((p.x - fit.left()) / fit.width()).clamp(0.0, 1.0));
                        }
                        // A handle mid-way down, and labels either side, on dark pills so
                        // they show on any picture.
                        let painter = ui.painter();
                        let mid = egui::pos2(x, fit.center().y);
                        painter.circle(mid, 13.0, egui::Color32::from_black_alpha(170), (2.0, egui::Color32::WHITE));
                        for dx in [-4.0f32, 4.0] {
                            let tip = if dx < 0.0 { -4.0 } else { 4.0 };
                            painter.add(egui::Shape::convex_polygon(
                                vec![
                                    egui::pos2(mid.x + dx + tip, mid.y),
                                    egui::pos2(mid.x + dx, mid.y - 4.0),
                                    egui::pos2(mid.x + dx, mid.y + 4.0),
                                ],
                                egui::Color32::WHITE,
                                egui::Stroke::NONE,
                            ));
                        }
                        let font = egui::FontId::proportional(14.0);
                        let y = fit.top() + 10.0;
                        let right = if enhanced { "Enhanced" } else { "Enhanced (VSR isn't changing this video)" };
                        for (text, pos, align) in [
                            ("Original", egui::pos2(x - 10.0, y), egui::Align2::RIGHT_TOP),
                            (right, egui::pos2(x + 10.0, y), egui::Align2::LEFT_TOP),
                        ] {
                            let galley = painter.layout_no_wrap(text.into(), font.clone(), egui::Color32::WHITE);
                            let r = align.anchor_size(pos, galley.size()).expand2(egui::vec2(6.0, 3.0));
                            painter.rect_filled(r, 4.0, egui::Color32::from_black_alpha(170));
                            painter.galley(r.min + egui::vec2(6.0, 3.0), galley, egui::Color32::WHITE);
                        }
                    }
                    if view.video.is_none() {
                        ui.painter().text(
                            central.center(),
                            egui::Align2::CENTER_CENTER,
                            "Drop a video here, or press Open…",
                            egui::FontId::proportional(20.0),
                            egui::Color32::GRAY,
                        );
                    }
                });
            })
        };
        self.host.platform_output(output.platform_output);
        if let Some(w) = wipe_drag {
            self.wipe = w;
        }
        if double_clicked {
            self.toggle_fullscreen();
        }
        for a in actions {
            match a {
                Action::TogglePlay => self.toggle_play(),
                Action::Audio(t) => self.select_audio(t, true),
                Action::Subtitles(t) => self.select_subtitles(t, true),
                Action::SecondSubtitles(t) => self.select_second_subtitles(t),
                Action::Seek(s) => self.seek(s),
                Action::Open => self.open_dialog(),
                Action::Fullscreen => self.toggle_fullscreen(),
                Action::ResetCounts => self.stats.reset_counts(),
                Action::SetupVsr => self.setup_vsr(),
            }
        }

        // The video's rectangle, in physical pixels.
        let ppp = output.pixels_per_point;
        self.rect = match (&self.media, central.is_positive()) {
            (Some(m), true) => {
                let area = Rect {
                    x: central.left() * ppp,
                    y: central.top() * ppp,
                    w: central.width() * ppp,
                    h: central.height() * ppp,
                };
                Rect::fit(area, m.info.aspect as f32)
            }
            _ => Rect::default(),
        };
        self.send_changes();

        // Subtitles, drawn for the screen's pixels.
        let display = (self.display.config.width, self.display.config.height);
        let position = self.position();
        if let Some(m) = &mut self.media {
            let r = &self.rect;
            let video = sharpsight_subs::Rect::new(r.x as i32, r.y as i32, r.w as u32, r.h as u32);
            if let Some(b) = m.subs.draw(position, display, video, &self.settings.subtitles) {
                self.display.set_subtitles(b);
            }
        }

        let primitives = self.egui.tessellate(output.shapes, ppp);
        let wipe =
            (self.settings.compare && self.rect.w > 0.0).then(|| (self.rect.x + self.rect.w * self.wipe).round());
        self.display.draw(&Frame {
            rect: self.rect,
            wipe,
            egui: &primitives,
            egui_textures: &output.textures_delta,
            pixels_per_point: ppp,
        })?;
        self.stats.displayed(started.elapsed().as_secs_f32() * 1000.0);

        let delay = output.viewport_output.get(&egui::ViewportId::ROOT).map(|v| v.repaint_delay);
        if delay.is_some_and(|d| d.is_zero())
            || setup.is_some()
            || self.pending_target.is_some()
            || self.media.as_ref().is_some_and(|m| m.subs.waiting())
            || self.media.as_ref().is_some_and(|m| m.player.playing)
        {
            self.host.request_redraw();
        }
        if matches!(self.host, Host::Window { .. }) && self.last_save.elapsed().as_secs() >= 5 {
            self.settings.save();
            self.last_save = Instant::now();
        }
        Ok(())
    }

    /// Looks at the display (every couple of seconds, or `now`): whether it's in HDR mode,
    /// how bright it is, and so how HDR video's to be shown.
    fn check_screen(&mut self, now: bool) {
        if !now && self.screen_checked.is_some_and(|t| t.elapsed() < Duration::from_secs(2)) {
            return;
        }
        self.screen_checked = Some(Instant::now());
        let o = self.settings.hdr_output;
        let info = match std::env::var("SHARPSIGHT_TEST_HDR").ok().and_then(|v| v.parse::<f32>().ok()) {
            // Checks without an HDR display: as if there were one.
            Some(white) => Some(wgpu::DisplayHdrInfo {
                luminance: Some(wgpu::DisplayLuminance {
                    max_nits: Some(
                        std::env::var("SHARPSIGHT_TEST_HDR_PEAK").ok().and_then(|v| v.parse().ok()).unwrap_or(1000.0),
                    ),
                    sdr_white_nits: Some(white),
                    ..Default::default()
                }),
                coarse: Some(wgpu::DisplayCoarseRange { high_dynamic_range: Some(true), gamut: None }),
                ..Default::default()
            }),
            None => self.display.display_hdr(),
        };
        let hdr_mode = info.as_ref().and_then(|i| i.coarse).and_then(|c| c.high_dynamic_range);
        let lum = info.as_ref().and_then(|i| i.luminance);
        let reported_peak = lum.and_then(|l| l.max_nits).filter(|n| (100.0..=10000.0).contains(n));
        let reported_white = lum.and_then(|l| l.sdr_white_nits).filter(|n| (40.0..=1000.0).contains(n));
        let peak = if o.display_peak > 0.0 { o.display_peak } else { reported_peak.unwrap_or(1000.0) };
        let white = if o.hdr_sdr_white > 0.0 { o.hdr_sdr_white } else { reported_white.unwrap_or(203.0) };
        let use_hdr = hdr_mode == Some(true) && self.display.hdr_capable() && o.use_hdr_display;
        self.display.hdr_white = white;
        self.display_state = panel::DisplayState {
            hdr_mode,
            capable: self.display.hdr_capable(),
            peak: reported_peak,
            sdr_white: reported_white,
            drawing_hdr: self.display.hdr().is_some(),
        };
        self.screen = engine::Screen {
            hdr: use_hdr.then_some((peak, white)),
            tone_map: o.tone_map,
            measure: o.measure,
            sdr_white: o.sdr_white,
        };
    }

    /// Tells the engine about changed settings, sizes and comparing.
    fn send_changes(&mut self) {
        self.check_screen(false);
        let Some(m) = &self.media else { return };
        let mut changed = false;
        if self.sent_screen != Some(self.screen) {
            m.engine.send(Command::Screen(self.screen));
            self.sent_screen = Some(self.screen);
            changed = true;
        }
        if self.sent_enhance.as_ref() != Some(&self.settings.enhance) {
            m.engine.send(Command::Enhance(self.settings.enhance.clone()));
            self.sent_enhance = Some(self.settings.enhance.clone());
            changed = true;
        }
        if self.sent_deint != Some(self.settings.deinterlace) {
            m.engine.send(Command::Deinterlace(self.settings.deinterlace));
            self.sent_deint = Some(self.settings.deinterlace);
            changed = true;
        }
        // A new size is sent once it's settled (a window being dragged bigger goes through
        // dozens, and each rebuilds VSR); till then the last output's scaled to fit.
        let target = (self.rect.w as u32, self.rect.h as u32);
        if target.0 > 0 && target != self.sent_target {
            match self.pending_target {
                Some((t, since)) if t == target && since.elapsed() >= TARGET_SETTLE => {
                    m.engine.send(Command::Target(target.0, target.1));
                    self.sent_target = target;
                    self.pending_target = None;
                    changed = true;
                }
                Some((t, _)) if t == target => {}
                _ => self.pending_target = Some((target, Instant::now())),
            }
        } else {
            self.pending_target = None;
        }
        if self.settings.compare != self.sent_compare {
            m.engine.send(Command::Compare(self.settings.compare));
            self.sent_compare = self.settings.compare;
            changed = true;
        }
        if changed {
            self.refresh();
        }
    }
}

fn egui_fit(area: egui::Rect, aspect: f32) -> egui::Rect {
    let (w, h) = if area.width() / area.height() > aspect {
        (area.height() * aspect, area.height())
    } else {
        (area.width(), area.width() / aspect)
    };
    egui::Rect::from_center_size(area.center(), egui::vec2(w, h))
}

/// Draws the whole window offscreen and saves it as a PNG: the UI as it'd look, for checks
/// without a screen.
#[derive(clap::Args)]
pub struct Screenshot {
    file: PathBuf,
    /// Where to save it.
    #[arg(long)]
    png: PathBuf,
    /// Window size, WxH.
    #[arg(long, default_value = "1600x900")]
    size: String,
    /// Seconds of playback before the picture's taken.
    #[arg(long, default_value_t = 2.0)]
    after: f64,
    /// Pause first (the play button and paused readouts).
    #[arg(long)]
    paused: bool,
    /// Show the before/after wipe, at this fraction across.
    #[arg(long)]
    wipe: Option<f32>,
    /// VSR off.
    #[arg(long)]
    off: bool,
    /// RTX HDR on (for SDR video on an HDR display).
    #[arg(long)]
    rtx_hdr: bool,
    /// Play the sound too (muted), so the picture follows its clock.
    #[arg(long)]
    audio: bool,
    /// Things to do on the way, as SECS:ACTION, where ACTION is seek=S, pause, play,
    /// audio=TRACK (the menu's, from 0; or audio=none), click=X,Y or hover=X,Y.
    /// Repeatable.
    #[arg(long = "do")]
    script: Vec<String>,
}

enum Step {
    Click(f32, f32),
    Hover(f32, f32),
    Seek(f64),
    Pause,
    Play,
    Audio(Option<usize>),
    Subs(Option<usize>),
    Subs2(Option<usize>),
}

fn parse_step(s: &str) -> Result<(f64, Step)> {
    let (t, a) = anyhow::Context::context(s.split_once(':'), "expected SECS:ACTION")?;
    let (name, arg) = a.split_once('=').unwrap_or((a, ""));
    let step = match name {
        "seek" => Step::Seek(arg.parse()?),
        "click" | "hover" => {
            let (x, y) = anyhow::Context::context(arg.split_once(','), "expected X,Y")?;
            let (x, y) = (x.parse()?, y.parse()?);
            if name == "click" { Step::Click(x, y) } else { Step::Hover(x, y) }
        }
        "pause" => Step::Pause,
        "play" => Step::Play,
        "audio" | "subs" | "subs2" => {
            let track = if arg == "none" { None } else { Some(arg.parse()?) };
            match name {
                "audio" => Step::Audio(track),
                "subs" => Step::Subs(track),
                _ => Step::Subs2(track),
            }
        }
        _ => anyhow::bail!("unknown action {name}"),
    };
    Ok((t.parse()?, step))
}

pub fn screenshot(a: Screenshot) -> Result<()> {
    let (w, h) = anyhow::Context::context(a.size.split_once('x'), "--size is WxH")?;
    let size = (w.parse()?, h.parse()?);
    let mut settings = Settings { compare: a.wipe.is_some(), ..Settings::default() };
    settings.enhance.enabled = !a.off;
    settings.enhance.hdr.enabled = a.rtx_hdr;
    let mut ui = Ui::headless(size, settings)?;
    ui.audio_off = !a.audio;
    ui.force_mute = true;
    if let Some(f) = a.wipe {
        ui.wipe = f;
    }
    ui.open(&a.file);
    let mut steps = a.script.iter().map(|s| parse_step(s)).collect::<Result<Vec<_>>>()?;
    steps.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut steps = std::collections::VecDeque::from(steps);
    let started = Instant::now();
    let mut paused = false;
    while started.elapsed().as_secs_f64() < a.after {
        while steps.front().is_some_and(|(t, _)| started.elapsed().as_secs_f64() >= *t) {
            let (t, step) = steps.pop_front().expect("checked");
            let was = ui.media.as_ref().map(|m| m.player.position());
            match step {
                Step::Click(x, y) | Step::Hover(x, y) => {
                    if let Host::Headless { events, .. } = &mut ui.host {
                        let pos = egui::pos2(x, y);
                        events.push(egui::Event::PointerMoved(pos));
                        if matches!(step, Step::Click(..)) {
                            for pressed in [true, false] {
                                events.push(egui::Event::PointerButton {
                                    pos,
                                    button: egui::PointerButton::Primary,
                                    pressed,
                                    modifiers: egui::Modifiers::NONE,
                                });
                            }
                        }
                    }
                }
                Step::Seek(secs) => ui.seek(secs),
                Step::Pause | Step::Play => {
                    let playing = ui.media.as_ref().is_some_and(|m| m.player.playing);
                    if playing == matches!(step, Step::Pause) {
                        ui.toggle_play();
                    }
                }
                Step::Audio(track) => ui.select_audio(track, true),
                Step::Subs(track) => ui.select_subtitles(track, true),
                Step::Subs2(track) => ui.select_second_subtitles(track),
            }
            println!("{t:.1}s: done, position was {was:?}");
        }
        ui.redraw()?;
        if a.paused && !paused && started.elapsed().as_secs_f64() > a.after * 0.5 {
            ui.toggle_play();
            paused = true;
        }
        std::thread::sleep(std::time::Duration::from_millis(16));
    }
    // A couple more so the panel's readouts settle on the last state.
    for _ in 0..3 {
        ui.redraw()?;
    }
    if let Some(e) = &ui.error {
        eprintln!("error: {e}");
    }
    if let Some(m) = &ui.media {
        let pos = m.audio.as_ref().and_then(|a| a.position());
        let st = m.audio.as_ref().map(|a| a.output().stats());
        println!(
            "position {:.3}, audio {pos:?} {st:?}, dropped {} late {}",
            m.player.position(),
            ui.stats.dropped,
            ui.stats.late
        );
    }
    let (w, h, px) = ui.display.capture()?;
    crate::enginetest::save_png(&a.png, w, h, &px)?;
    println!("saved {w}x{h}");
    Ok(())
}
