//! The player window: winit's events, the engine's frames, egui's controls, and drawing.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::engine::{self, Command, EngineEvent, FrameInfo};
use crate::panel::{self, Action, PanelState};
use crate::player::Player;
use crate::render::{Display, Frame, Rect};
use crate::settings::{Enhance, Settings};
use crate::source::{Source, VideoInfo, pipe::PipeSource};
use crate::stats::Stats;

#[derive(Debug, Clone)]
pub enum Wake {
    /// The engine has something.
    Engine,
    /// Setup finished (or failed).
    Setup,
}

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
    engine: engine::Handle,
    player: Player,
    info: VideoInfo,
    frame: Option<FrameInfo>,
}

struct Ui {
    window: Arc<Window>,
    display: Display,
    egui: egui::Context,
    egui_winit: egui_winit::State,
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
    sent_target: (u32, u32),
    sent_compare: bool,
    /// The wipe line, as a fraction across the video.
    wipe: f32,
    proxy: EventLoopProxy<Wake>,
    last_save: Instant,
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
            ui.window.request_redraw();
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(ui) = &mut self.ui else { return };
        let response = ui.egui_winit.on_window_event(&ui.window, &event);
        if response.repaint {
            ui.window.request_redraw();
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
                ui.window.request_redraw();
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
            ui.window.request_redraw();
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
        let display = Display::new(window.clone())?;
        let egui = egui::Context::default();
        egui.set_visuals(egui::Visuals::dark());
        let egui_winit = egui_winit::State::new(
            egui.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(display.max_texture_side()),
        );
        let settings = Settings::load();
        Ok(Self {
            window,
            display,
            egui,
            egui_winit,
            settings,
            panel: PanelState::default(),
            media: None,
            stats: Stats::default(),
            error: None,
            setup: Arc::new(Mutex::new(None)),
            rect: Rect::default(),
            sent_enhance: None,
            sent_target: (0, 0),
            sent_compare: false,
            wipe: 0.5,
            proxy,
            last_save: Instant::now(),
        })
    }

    fn open(&mut self, path: &Path) {
        // The old engine stops before the new one starts (they share the GPU).
        self.media = None;
        self.display.clear_video();
        self.error = None;
        let source: Box<dyn Source> = match PipeSource::open(path) {
            Ok(s) => Box::new(s),
            Err(e) => {
                self.error = Some(format!("Couldn't open {}: {e:#}", path.display()));
                self.window.request_redraw();
                return;
            }
        };
        let info = source.info();
        let proxy = self.proxy.clone();
        let target = self.target_size(&info);
        let engine = engine::start(source, self.settings.enhance.clone(), target, move || {
            let _ = proxy.send_event(Wake::Engine);
        });
        engine.send(Command::Compare(self.settings.compare));
        // Serial 0, waiting for the engine's first frame.
        let mut player = Player::new(info.fps);
        player.playing = true;
        player.clock.run(true);
        engine.send(Command::Play(true));
        self.sent_enhance = Some(self.settings.enhance.clone());
        self.sent_target = target;
        self.sent_compare = self.settings.compare;
        self.stats = Stats::default();
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.window.set_title(&format!("{name} - Sharpsight"));
        self.media = Some(Media { engine, player, info, frame: None });
        self.window.request_redraw();
    }

    /// The size frames should be made at for the current rectangle.
    fn target_size(&self, info: &VideoInfo) -> (u32, u32) {
        if self.rect.w > 0.0 { (self.rect.w as u32, self.rect.h as u32) } else { (info.width, info.height) }
    }

    fn toggle_play(&mut self) {
        let Some(m) = &mut self.media else { return };
        if m.player.finished() {
            let serial = m.player.restart().0;
            m.engine.send(Command::Seek { secs: 0.0, serial });
        }
        m.player.playing = !m.player.playing;
        m.player.clock.run(m.player.playing);
        m.engine.send(Command::Play(m.player.playing));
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
        self.window.request_redraw();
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
        let full = self.window.fullscreen().is_some();
        self.window.set_fullscreen(if full { None } else { Some(Fullscreen::Borderless(None)) });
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
        let proxy = self.proxy.clone();
        *status.lock().unwrap() = Some("Starting the download…".into());
        std::thread::spawn(move || {
            let say = |s: &str| {
                *status.lock().unwrap() = Some(s.to_string());
                let _ = proxy.send_event(Wake::Engine);
            };
            let result = sharpsight_vfx::setup::install(&say);
            *status.lock().unwrap() = match result {
                Ok(_) => None,
                Err(e) => Some(format!("Setup failed: {e:#}")),
            };
            let _ = proxy.send_event(Wake::Setup);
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
            Key::Named(NamedKey::Escape) if self.window.fullscreen().is_some() => self.toggle_fullscreen(),
            Key::Named(NamedKey::Tab) => self.settings.show_panel = !self.settings.show_panel,
            Key::Character(c) => match c.to_lowercase().as_str() {
                "f" => self.toggle_fullscreen(),
                "e" => self.settings.enhance.enabled = !self.settings.enhance.enabled,
                "c" => self.settings.compare = !self.settings.compare,
                "o" if ctrl => self.open_dialog(),
                _ => {}
            },
            _ => {}
        }
        self.window.request_redraw();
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
                    if let Some(stale) = m.player.push(out) {
                        let _ = m.engine.free.send(stale.slot);
                    }
                }
                EngineEvent::End { serial } => m.player.end(serial),
                EngineEvent::Error(e) => self.error = Some(e),
            }
        }
        let tick = m.player.tick();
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

    fn redraw(&mut self) -> Result<()> {
        let started = Instant::now();
        self.take_frames();

        let raw = self.egui_winit.take_egui_input(&self.window);
        let mut actions = Vec::new();
        let summary = self.stats.summary();
        let setup = self.setup.lock().unwrap().clone();
        let fullscreen = self.window.fullscreen().is_some();
        let mut central = egui::Rect::NOTHING;
        let mut wipe_drag: Option<f32> = None;
        let mut double_clicked = false;
        let video_aspect = self.media.as_ref().map(|m| m.info.width as f32 / m.info.height.max(1) as f32);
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
            };
            let settings = &mut self.settings;
            let state = &mut self.panel;
            let wipe = self.wipe;
            let compare = settings.compare;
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
                        // Labels either side of the line.
                        let painter = ui.painter();
                        let font = egui::FontId::proportional(14.0);
                        let y = fit.top() + 8.0;
                        painter.text(
                            egui::pos2(x - 8.0, y),
                            egui::Align2::RIGHT_TOP,
                            "Original",
                            font.clone(),
                            egui::Color32::WHITE,
                        );
                        painter.text(
                            egui::pos2(x + 8.0, y),
                            egui::Align2::LEFT_TOP,
                            "Enhanced",
                            font,
                            egui::Color32::WHITE,
                        );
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
        self.egui_winit.handle_platform_output(&self.window, output.platform_output);
        if let Some(w) = wipe_drag {
            self.wipe = w;
        }
        if double_clicked {
            self.toggle_fullscreen();
        }
        for a in actions {
            match a {
                Action::TogglePlay => self.toggle_play(),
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
                Rect::fit(area, m.info.width as f32 / m.info.height.max(1) as f32)
            }
            _ => Rect::default(),
        };
        self.send_changes();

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
            || self.media.as_ref().is_some_and(|m| m.player.playing)
        {
            self.window.request_redraw();
        }
        if self.last_save.elapsed().as_secs() >= 5 {
            self.settings.save();
            self.last_save = Instant::now();
        }
        Ok(())
    }

    /// Tells the engine about changed settings, sizes and comparing.
    fn send_changes(&mut self) {
        let Some(m) = &self.media else { return };
        let mut changed = false;
        if self.sent_enhance.as_ref() != Some(&self.settings.enhance) {
            m.engine.send(Command::Enhance(self.settings.enhance.clone()));
            self.sent_enhance = Some(self.settings.enhance.clone());
            changed = true;
        }
        let target = (self.rect.w as u32, self.rect.h as u32);
        if target.0 > 0 && target != self.sent_target {
            m.engine.send(Command::Target(target.0, target.1));
            self.sent_target = target;
            changed = true;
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
