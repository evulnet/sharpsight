//! The player window: winit's events, the engine's frames, egui's controls, and drawing.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::monitor::VideoModeHandle;
use winit::window::{Fullscreen, Window, WindowId};

use crate::refresh;

use crate::audio::Audio;
use crate::engine::{self, Command, EngineEvent, FrameInfo};
use crate::panel::{self, Action, PanelState};
use crate::player::Player;
use crate::render::{Display, Frame, Rect};
use crate::settings::{ASPECTS, Enhance, Family, SPEEDS, Settings, ZOOM, delay_label, speed_label};
use crate::shortcuts::{Act, Chord};
use crate::shot::ShotKind;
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
    /// The update check has an answer.
    Update,
    /// An export's got further.
    Export,
    /// A video opened elsewhere, to play here (see [`crate::instance`]).
    Open(PathBuf),
}

/// How long a message stays over the video.
const OSD_FOR: Duration = Duration::from_millis(1800);
/// Sound whose position hasn't moved for this long has stopped being the clock.
const SOUND_STALLED: Duration = Duration::from_millis(400);
/// Playing with no new picture for this long is logged (with the player's state).
const STUCK: Duration = Duration::from_secs(3);

/// How long the video's size has to stay put before VSR's rebuilt for it.
const TARGET_SETTLE: std::time::Duration = std::time::Duration::from_millis(150);

pub fn run(file: Option<PathBuf>) -> Result<()> {
    log::info!("Sharpsight {} on {}", env!("CARGO_PKG_VERSION"), std::env::consts::OS);
    let event_loop = EventLoop::<Wake>::with_user_event().build()?;
    let proxy = event_loop.create_proxy();
    let _listening = crate::instance::listen(proxy.clone());
    crate::watch::spawn();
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
    /// The last step back's target, while it's being made.
    step_target: Option<f64>,
    /// The seek bar's thumbnails (for files whose length is known).
    thumbs: Option<crate::thumbs::Thumbs>,
}

/// Where the UI runs: a window, or (for checks without a screen) an offscreen picture.
pub enum Host {
    Window { window: Arc<Window>, egui_winit: Box<egui_winit::State>, proxy: EventLoopProxy<Wake> },
    Headless { size: (u32, u32), events: Vec<egui::Event>, started: Instant, fullscreen: bool },
}

impl Host {
    /// The display's refresh rate, Hz (SHARPSIGHT_TEST_HZ without a window; else 60).
    fn refresh_hz(&self) -> f64 {
        let window = match self {
            Host::Window { window, .. } => window.current_monitor().and_then(|m| m.refresh_rate_millihertz()),
            Host::Headless { .. } => None,
        };
        let test = std::env::var("SHARPSIGHT_TEST_HZ").ok().and_then(|v| v.parse::<f64>().ok());
        window.map(crate::refresh::hz).or(test).filter(|hz| *hz >= 20.0).unwrap_or(60.0)
    }

    /// Shows the window (if it's minimised) and brings it forward.
    fn come_forward(&self) {
        if let Host::Window { window, .. } = self {
            window.set_minimized(false);
            window.focus_window();
        }
    }

    /// Lets the window be moved by the mouse, the button held down now.
    fn drag_window(&self) {
        if let Host::Window { window, .. } = self
            && let Err(e) = window.drag_window()
        {
            log::debug!("moving the window: {e}");
        }
    }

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

    /// The window's monitor's mode now, and the modes it lists (None without a window).
    fn display_modes(&self) -> Option<(refresh::Mode, Vec<(refresh::Mode, VideoModeHandle)>)> {
        let Host::Window { window, .. } = self else { return None };
        let monitor = window.current_monitor()?;
        let size = monitor.size();
        let now = refresh::Mode {
            size: (size.width, size.height),
            bit_depth: 32,
            millihertz: monitor.refresh_rate_millihertz()?,
        };
        let modes = monitor
            .video_modes()
            .map(|v| {
                let size = v.size();
                let mode = refresh::Mode {
                    size: (size.width, size.height),
                    bit_depth: v.bit_depth(),
                    millihertz: v.refresh_rate_millihertz(),
                };
                (mode, v)
            })
            .collect();
        Some((now, modes))
    }

    /// Full screen in a display mode of its own (the display's own comes back when it ends).
    fn set_exclusive(&mut self, mode: VideoModeHandle) {
        if let Host::Window { window, .. } = self {
            window.set_fullscreen(Some(Fullscreen::Exclusive(mode)));
        }
    }

    /// The window's inside, physical pixels (None without a window, or maximised).
    fn resizable_size(&self) -> Option<(f32, f32)> {
        let Host::Window { window, .. } = self else { return None };
        if window.is_maximized() || window.fullscreen().is_some() {
            return None;
        }
        let s = window.inner_size();
        Some((s.width as f32, s.height as f32))
    }

    /// Room for the window on its monitor, physical pixels.
    fn monitor_size(&self) -> Option<(f32, f32)> {
        let Host::Window { window, .. } = self else { return None };
        let s = window.current_monitor()?.size();
        Some((s.width as f32, s.height as f32))
    }

    fn resize(&self, size: (f32, f32)) {
        if let Host::Window { window, .. } = self {
            let _ = window.request_inner_size(winit::dpi::PhysicalSize::new(size.0.round(), size.1.round()));
            // Kept on its monitor, about where its middle was (a window made tall for a
            // portrait video would go off the bottom).
            let (Ok(at), Some(mon)) = (window.outer_position(), window.current_monitor()) else { return };
            let (now, outer) = (window.inner_size(), window.outer_size());
            let (frame_w, frame_h) = (outer.width as f32 - now.width as f32, outer.height as f32 - now.height as f32);
            let (w, h) = (size.0 + frame_w, size.1 + frame_h);
            let (mx, my) = (mon.position().x as f32, mon.position().y as f32);
            let (mw, mh) = (mon.size().width as f32, mon.size().height as f32);
            let centre = (at.x as f32 + outer.width as f32 / 2.0, at.y as f32 + outer.height as f32 / 2.0);
            let x = (centre.0 - w / 2.0).min(mx + mw - w).max(mx);
            let y = (centre.1 - h / 2.0).min(my + mh - h).max(my);
            if (x - at.x as f32).abs() >= 1.0 || (y - at.y as f32).abs() >= 1.0 {
                window.set_outer_position(winit::dpi::PhysicalPosition::new(x.round() as i32, y.round() as i32));
            }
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

/// Choosing a crop: the drag across the picture, in points, and whether to play on after.
#[derive(Debug, Clone, Copy)]
struct Choosing {
    from: Option<egui::Pos2>,
    to: Option<egui::Pos2>,
    resume: bool,
}

pub struct Ui {
    host: Host,
    display: Display,
    egui: egui::Context,
    settings: Settings,
    panel: PanelState,
    /// The thumbnail shown over the seek bar: its texture, and which (time, generation).
    thumb_tex: Option<(egui::TextureHandle, (u64, u64))>,
    media: Option<Media>,
    stats: Stats,
    error: Option<String>,
    /// Why there's no NVIDIA GPU to play on (Sharpsight needs one): nothing's played.
    no_gpu: Option<String>,
    setup: Arc<Mutex<Option<String>>>,
    /// A newer release, once the check's found one.
    update: Arc<Mutex<Option<crate::update::Newer>>>,
    /// Offered for video files, by this exe (Windows).
    registered: bool,
    /// The rectangle the video's drawn in, in physical pixels.
    rect: Rect,
    /// What the engine was last told, to send only changes.
    sent_enhance: Option<Enhance>,
    sent_deint: Option<crate::settings::Deinterlace>,
    sent_target: (u32, u32),
    sent_compare: bool,
    /// The wipe line, as a fraction across the video.
    wipe: f32,
    /// The key held down to see the original (all of it, unenhanced) while it's held.
    hold: Option<winit::keyboard::PhysicalKey>,
    /// Full screen: the panel's over the video because the pointer went to the right edge
    /// (`peek`, till it leaves), or because it was asked for (`pinned`, Tab).
    peek: bool,
    pinned: bool,
    /// Matching the refresh rate (see refresh.rs): the frame rate last matched for, and the
    /// display's own mode while it's been switched away from.
    refresh_for: Option<f64>,
    desktop_mode: Option<refresh::Mode>,
    /// Where the panel and the controls were last drawn over the video, in points.
    over_panel: egui::Rect,
    over_bar: egui::Rect,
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
    /// When the display was last looked at, and the playing speed then.
    screen_checked: Option<(Instant, f64)>,
    /// The time of a new picture going on screen this draw (to see how late it's presented).
    shown_pts: Option<f64>,
    /// When a new picture last went up while playing, and whether being stuck since was
    /// logged: playing with nothing new for long is written down, to find out why.
    last_new: (Instant, bool),
    /// The grain's number for the video frame on screen.
    grain_seed: u32,
    /// How long drawing takes (smoothed), so pacing by frames wakes that much early.
    draw_ms: f32,
    /// A message over the video, and when it was put up.
    osd: Option<(String, Instant)>,
    /// The keys, as last worked out from the settings.
    keys: (crate::shortcuts::Shortcuts, std::collections::HashMap<Chord, Act>),
    /// A screenshot waiting for its picture (the original, if it's not on the display yet).
    /// Screenshots asked for, taken in turn (one may wait for the original).
    pending_shot: std::collections::VecDeque<ShotKind>,
    sent_crop: Option<bool>,
    /// Playing the playlist through: where it's up to.
    list: Option<crate::playlist::Cursor>,
    /// Subtitles picked by hand while playing the playlist through (as remembered for a
    /// folder): kept for the rest of the list, whatever folders its videos are in.
    list_subs: Option<String>,
    /// The video's ended, and the playlist goes on to the next.
    list_ended: bool,
    /// The sound clock's last position, and when it got there (to tell it's stopped).
    sound_seen: Option<(f64, Instant)>,
    /// A crop of the user's choosing, for this video only: fractions of the picture (its own
    /// way up), left, top, width, height. Only it is converted and enhanced.
    region: Option<[f32; 4]>,
    sent_region: Option<[f32; 4]>,
    /// Choosing a crop.
    choosing: Option<Choosing>,
    /// The window's size before it was fitted to the crop (physical pixels), to go back to.
    before_crop: Option<(f32, f32)>,
    /// The window's to be fitted to the crop, once a frame of it's in.
    fit_crop: bool,
    /// The window's to take a newly opened video's shape, once its first frame's here.
    fit_video: bool,
    /// The window was just moved by dragging the picture.
    moved_window: bool,
    /// The part of the picture shown (cropped), as fractions: left, top, width, height.
    crop: [f32; 4],
    /// The size VSR's asked for: the whole picture at the scale it's shown.
    target: (u32, u32),
    /// The video's rectangle last drawn, in points (for the wipe and panning).
    rect_points: egui::Rect,
    /// Quit was asked for.
    quit: bool,
    /// Exports: the queue, and the open video's part marked for one.
    exports: crate::export::Queue,
    marks: (Option<f64>, Option<f64>),
    /// When closing was put off for an export running.
    close_warned: Option<Instant>,
    /// When the engine passed over frames too late to show, lately (the GPU not keeping
    /// up), and whether that's been pointed out for this video.
    skips: std::collections::VecDeque<Instant>,
    behind_said: bool,
    /// The GPU's encoders.
    codecs: Vec<crate::export::Codec>,
}

impl ApplicationHandler<Wake> for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.ui.is_some() {
            return;
        }
        match Ui::new(el, self.proxy.clone()) {
            Ok(mut ui) => {
                if let Some(f) = self.file.take() {
                    ui.open_any(&f);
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
        if let Wake::Open(p) = &w {
            match &mut self.ui {
                Some(ui) => {
                    ui.host.come_forward();
                    ui.open_any(p);
                    ui.host.request_redraw();
                }
                None => self.file = Some(p.clone()),
            }
            return;
        }
        if let Some(ui) = &mut self.ui {
            if let Wake::Setup = w
                && let Some(m) = &ui.media
            {
                m.engine.send(Command::RetrySdk);
                ui.refresh();
            }
            if ui.paced_by_frames() && matches!(w, Wake::Engine) {
                // Drawn when it's due (see about_to_wait), not as it comes.
                ui.receive_frames();
            } else {
                ui.host.request_redraw();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        crate::watch::window(crate::watch::Step::Events);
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
                if ui.exports.busy() && ui.close_warned.is_none_or(|t| t.elapsed() > Duration::from_secs(8)) {
                    ui.close_warned = Some(Instant::now());
                    ui.say("Exporting: close again to stop the export and quit");
                    return;
                }
                ui.restore_display();
                ui.remember_position();
                ui.settings.save();
                // Stops the engine before the window goes.
                ui.media = None;
                el.exit();
            }
            WindowEvent::Resized(size) => {
                ui.display.resize(size.width, size.height);
                ui.host.request_redraw();
            }
            WindowEvent::DroppedFile(path) => ui.dropped(path),
            // Let go of the key held for the original, whatever has the keyboard now.
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Released && ui.hold == Some(event.physical_key) =>
            {
                ui.release_hold();
            }
            WindowEvent::Focused(false) if ui.hold.is_some() => ui.release_hold(),
            WindowEvent::KeyboardInput { event, .. } if !response.consumed && !ui.egui.egui_wants_keyboard_input() => {
                ui.key(&event);
                if ui.quit {
                    ui.restore_display();
                    ui.remember_position();
                    ui.settings.save();
                    ui.media = None;
                    el.exit();
                }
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
        crate::watch::window(crate::watch::Step::Idle);
        let Some(ui) = &mut self.ui else { return };
        if ui.paced_by_frames() {
            // Variable refresh: drawn when the next frame's due, so the display refreshes
            // then; with none queued, when the engine sends one.
            match ui.next_due() {
                Some(due) if due > Instant::now() + Duration::from_micros(500) => {
                    el.set_control_flow(ControlFlow::WaitUntil(due));
                    return;
                }
                Some(_) => ui.host.request_redraw(),
                None => {}
            }
        } else if ui.media.as_ref().is_some_and(|m| m.player.playing) {
            // Playing: draw every refresh (presenting waits for vsync).
            ui.host.request_redraw();
        }
        el.set_control_flow(ControlFlow::Wait);
    }
}

/// The icon: the exe's own on Windows (every size Windows wants), else drawn from the PNG.
/// What the window shows with no NVIDIA GPU to play on, in `area`: what's needed, and why
/// it isn't there (`why`, as CUDA said it).
fn no_gpu(ui: &mut egui::Ui, area: egui::Rect, why: &str) {
    let width = (area.width() - 80.0).clamp(200.0, 560.0);
    let rect = egui::Rect::from_center_size(area.center(), egui::vec2(width, 240.0));
    let layout = egui::Layout::top_down(egui::Align::Center);
    ui.scope_builder(egui::UiBuilder::new().max_rect(rect).layout(layout), |ui| {
        ui.label(egui::RichText::new("Sharpsight needs an NVIDIA graphics card").size(22.0).strong());
        ui.add_space(12.0);
        ui.label(
            "Every video plays through NVIDIA's CUDA and RTX Video Super Resolution, and this PC \
             has no NVIDIA GPU (or no NVIDIA driver) to run them.",
        );
        ui.add_space(6.0);
        ui.label("It takes an NVIDIA GeForce RTX graphics card (RTX 20 series or newer) with a current driver.");
        ui.add_space(12.0);
        ui.hyperlink_to("NVIDIA drivers", "https://www.nvidia.com/drivers");
        ui.add_space(12.0);
        ui.label(egui::RichText::new(why).small().weak());
    });
}

fn window_icon() -> Option<winit::window::Icon> {
    #[cfg(windows)]
    {
        use winit::platform::windows::IconExtWindows;
        winit::window::Icon::from_resource(1, None).map_err(|e| log::warn!("no icon: {e}")).ok()
    }
    #[cfg(not(windows))]
    {
        let mut r = png::Decoder::new(std::io::Cursor::new(include_bytes!("../assets/icon.png"))).read_info().ok()?;
        let mut buf = vec![0; r.output_buffer_size()?];
        let info = r.next_frame(&mut buf).ok()?;
        (info.color_type == png::ColorType::Rgba).then_some(())?;
        buf.truncate(info.buffer_size());
        winit::window::Icon::from_rgba(buf, info.width, info.height).ok()
    }
}

/// The panel's width to start with, docked, and over the video in full screen.
const PANEL_WIDTH: f32 = 340.0;
/// Full screen: the controls go once the pointer's been still this long (playing).
const BAR_IDLE: f32 = 2.5;
/// Full screen: the pointer this near the right edge brings the panel out.
const EDGE: f32 = 8.0;

/// Full screen's controls and panel, over the video rather than beside it: the controls
/// while the pointer moves (or it's paused), the panel at the right edge or asked for.
struct Overlays<'a> {
    peek: &'a mut bool,
    pinned: bool,
    /// Where each was drawn, for the next frame's hit tests.
    panel: &'a mut egui::Rect,
    bar: &'a mut egui::Rect,
}

impl Overlays<'_> {
    fn show(
        &mut self,
        ui: &mut egui::Ui,
        view: &panel::View,
        s: &mut Settings,
        st: &mut PanelState,
        actions: &mut Vec<Action>,
    ) {
        let ctx = ui.ctx().clone();
        let screen = ctx.content_rect();
        let (pointer, idle) = ctx.input(|i| (i.pointer.latest_pos(), i.pointer.time_since_last_movement()));
        // A menu or a drag that started in the panel keeps it out.
        let busy = egui::Popup::is_any_open(&ctx) || ctx.dragged_id().is_some();
        if let Some(p) = pointer {
            if p.x >= screen.right() - EDGE && !self.bar.contains(p) {
                *self.peek = true;
            } else if *self.peek && !busy && !self.panel.expand(24.0).contains(p) {
                *self.peek = false;
            }
        }
        let panel = self.pinned || *self.peek;
        let bar = panel
            || busy
            || !view.playing
            || idle < BAR_IDLE
            || pointer.is_some_and(|p| p.y >= screen.bottom() - 80.0 || self.bar.contains(p));
        let shown = ctx.animate_bool_with_time(egui::Id::unique("controls-over-shown"), bar, 0.2);
        *self.bar = egui::Rect::NOTHING;
        if shown > 0.0 {
            let r = egui::Area::new(egui::Id::unique("controls-over"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::LEFT_BOTTOM, egui::Vec2::ZERO)
                .show(&ctx, |ui| {
                    ui.multiply_opacity(shown);
                    let frame = egui::Frame::side_top_panel(ui.style());
                    frame.show(ui, |ui| {
                        ui.set_width(screen.width() - frame.total_margin().sum().x);
                        panel::controls(ui, view, s, st, actions);
                    });
                });
            *self.bar = r.response.rect;
        }
        *self.panel = egui::Rect::NOTHING;
        if panel {
            let bottom = if self.bar.is_positive() { self.bar.top() } else { screen.bottom() };
            let r = egui::Area::new(egui::Id::unique("enhance-over"))
                .order(egui::Order::Foreground)
                .anchor(egui::Align2::RIGHT_TOP, egui::Vec2::ZERO)
                .show(&ctx, |ui| {
                    let frame = egui::Frame::side_top_panel(ui.style());
                    frame.show(ui, |ui| {
                        let m = frame.total_margin().sum();
                        ui.set_width(PANEL_WIDTH - m.x);
                        ui.set_height((bottom - screen.top() - m.y).max(100.0));
                        panel::enhance(ui, view, s, st, actions);
                    });
                });
            *self.panel = r.response.rect;
        }
        if !bar && !panel {
            ctx.set_cursor_icon(egui::CursorIcon::None);
        }
    }
}

impl Ui {
    fn new(el: &ActiveEventLoop, proxy: EventLoopProxy<Wake>) -> Result<Self> {
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("Sharpsight")
                    .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 800.0))
                    .with_min_inner_size(winit::dpi::LogicalSize::new(480.0, 300.0))
                    .with_window_icon(window_icon()),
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
        let mut ui = Self::with(host, display, egui, Settings::load());
        ui.registered = std::env::current_exe().is_ok_and(|e| crate::register::registered(&e));
        ui.check_for_update();
        Ok(ui)
    }

    /// Asks GitHub for the latest release, if it's on and wasn't asked in the last day.
    fn check_for_update(&mut self) {
        if cfg!(feature = "store") {
            return;
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        if !self.settings.check_updates || now.saturating_sub(self.settings.update_checked) < 24 * 3600 {
            return;
        }
        self.settings.update_checked = now;
        let found = self.update.clone();
        let skip = self.settings.skip_version.clone();
        let wake = self.host.wake();
        std::thread::spawn(move || match crate::update::check() {
            Ok(Some(n)) if skip.as_deref() != Some(n.version.as_str()) => {
                log::info!("Sharpsight {} is out", n.version);
                *found.lock().unwrap() = Some(n);
                wake(Wake::Update);
            }
            Ok(_) => log::debug!("no newer release"),
            Err(e) => log::debug!("couldn't check for a newer release: {e:#}"),
        });
    }

    /// A UI drawn offscreen at `size`, for checks without a screen.
    pub fn headless(size: (u32, u32), settings: Settings) -> Result<Self> {
        let display = Display::new(None, size)?;
        let host = Host::Headless { size, events: Vec::new(), started: Instant::now(), fullscreen: false };
        Ok(Self::with(host, display, egui::Context::default(), settings))
    }

    fn with(host: Host, display: Display, egui: egui::Context, mut settings: Settings) -> Self {
        settings.settle_profiles();
        egui.set_visuals(egui::Visuals::dark());
        crate::fonts::install(&egui);
        // Ctrl +/- are the picture's zoom, not the controls'.
        egui.options_mut(|o| o.zoom_with_keyboard = false);
        Self {
            host,
            display,
            egui,
            settings,
            panel: PanelState::default(),
            thumb_tex: None,
            media: None,
            stats: Stats::default(),
            error: None,
            no_gpu: gpu_check().err().map(|e| {
                log::warn!("no GPU to play on: {e:#}");
                format!("{e:#}")
            }),
            setup: Arc::new(Mutex::new(None)),
            update: Arc::new(Mutex::new(None)),
            registered: false,
            rect: Rect::default(),
            sent_enhance: None,
            sent_deint: None,
            sent_target: (0, 0),
            sent_compare: false,
            wipe: 0.5,
            hold: None,
            peek: false,
            pinned: false,
            refresh_for: None,
            desktop_mode: None,
            over_panel: egui::Rect::NOTHING,
            over_bar: egui::Rect::NOTHING,
            last_save: Instant::now(),
            pending_target: None,
            screen: engine::Screen::default(),
            display_state: panel::DisplayState::default(),
            sent_screen: None,
            screen_checked: None,
            shown_pts: None,
            last_new: (Instant::now(), false),
            grain_seed: 0,
            draw_ms: 0.0,
            osd: None,
            keys: Default::default(),
            pending_shot: Default::default(),
            sent_crop: None,
            list: None,
            list_subs: None,
            list_ended: false,
            sound_seen: None,
            region: None,
            sent_region: None,
            choosing: None,
            before_crop: None,
            fit_crop: false,
            fit_video: false,
            moved_window: false,
            crop: [0.0, 0.0, 1.0, 1.0],
            target: (0, 0),
            rect_points: egui::Rect::NOTHING,
            quit: false,
            exports: Default::default(),
            marks: (None, None),
            close_warned: None,
            skips: Default::default(),
            behind_said: false,
            codecs: crate::export::Codec::ALL
                .into_iter()
                .filter(|c| sharpsight_media::has_encoder(c.encoder()))
                .collect(),
            audio_off: false,
            force_mute: std::env::var_os("SHARPSIGHT_MUTE").is_some_and(|v| v == "1"),
        }
    }

    /// The open video (its marked part) added to the exports.
    fn export_this(&mut self) {
        let Some(m) = &self.media else { return };
        let path = m.path.clone();
        let enhance = resolved(&self.settings, &path, &m.info);
        self.queue_export(&path, self.marks, Some((enhance, self.region)));
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        self.say(format!("Exporting {name}"));
    }

    /// `path` added to the exports, with the settings in use (and, for the open video, its
    /// source type and crop).
    fn queue_export(
        &mut self,
        path: &Path,
        marks: (Option<f64>, Option<f64>),
        open: Option<(Enhance, Option<[f32; 4]>)>,
    ) {
        let (enhance, region) = open.unwrap_or_else(|| {
            let mut e = self.settings.enhance.clone();
            if e.upscale.family == Family::Auto
                && let Some(f) = self.settings.file_source(path)
            {
                e.upscale.family = f;
            }
            e.upscale.for_engine();
            (e, None)
        });
        let s = self.settings.export.clone();
        self.exports.push(crate::export::Job {
            input: path.to_path_buf(),
            output: s.folder().join("x"),
            settings: s,
            enhance,
            deinterlace: self.settings.deinterlace,
            region,
            from: marks.0,
            to: marks.1,
        });
    }

    pub fn open(&mut self, path: &Path) {
        if self.no_gpu.is_some() {
            // The window says why.
            return;
        }
        crate::watch::keep_out(path);
        self.remember_position();
        // The old engine stops before the new one starts (they share the GPU).
        self.media = None;
        self.marks = (None, None);
        self.skips.clear();
        self.behind_said = false;
        // The profile it was played with last time; a new one keeps the one in use. Not
        // with changes to the one in use not saved: they're kept (and it's not remembered
        // as this file's).
        let mut remember = true;
        if let Some(name) = self.settings.file_profile(path).map(str::to_owned)
            && name != self.settings.profile
        {
            if self.settings.profile_changed() {
                remember = false;
                log::info!("profile: kept, with changes not saved (this file was last played with another)");
                self.say(format!(
                    "Kept your changes to {}, not saved (this video was last played with {name})",
                    self.settings.profile
                ));
            } else {
                self.settings.use_profile(&name);
                log::info!("profile: {name} (as this file was last played)");
            }
        }
        if remember {
            self.settings.played_with_profile(path);
        }
        // Each file starts with its sound in step, and fitted.
        self.settings.audio_delay = 0.0;
        let p = &mut self.settings.picture;
        (p.aspect, p.zoom, p.pan) = (None, 1.0, (0.0, 0.0));
        self.display.clear_video();
        self.display.set_subtitles(&[]);
        self.error = None;
        let (source, audio, tracks, audio_track, sub_track): (Box<dyn Source>, _, _, _, _) = match FfmpegSource::open(
            path,
        ) {
            Ok((s, demuxer)) => {
                let tracks = Tracks::new(demuxer.info(), path, s.start_time());
                // Playing on through the playlist, its pick comes before the folder's.
                if self.list.is_none() {
                    self.list_subs = None;
                }
                let mut choice = self.settings.folder_choice(path).cloned();
                if let Some(l) = &self.list_subs {
                    choice.get_or_insert_default().subtitles = Some(l.clone());
                }
                let folder = choice.as_ref();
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
                        speed: self.settings.speed,
                        delay: self.settings.audio_delay,
                        night: self.settings.night,
                        ..Default::default()
                    };
                    Audio::start(demuxer, stream, s.start_time(), opts, self.settings.passthrough).unwrap_or_else(|e| {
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
        let thumbs = info.duration.filter(|&d| d > 2.0).map(|d| {
            let wake = wake.clone();
            crate::thumbs::Thumbs::start(path.to_path_buf(), d, info.aspect, info.turns, move || wake(Wake::Engine))
        });
        // The size it's shown at is sent once it's laid out, on the next redraw.
        let share = self.display.sharer.clone();
        let enhance = resolved(&self.settings, path, &info);
        if self.settings.enhance.upscale.upscaler == crate::settings::Upscaler::Vsr
            && (self.settings.enhance.upscale.family == Family::Auto || self.settings.file_source(path).is_some())
        {
            log::info!(
                "source type: {} ({})",
                enhance.upscale.family.label(),
                source_reason(&self.settings, path, &info)
            );
        }
        let engine = engine::start(source, enhance.clone(), None, share, move || wake(Wake::Engine));
        engine.send(Command::Compare(self.settings.compare));
        engine.send(Command::Deinterlace(self.settings.deinterlace));
        self.sent_deint = Some(self.settings.deinterlace);
        engine.send(Command::AutoCrop(self.settings.picture.auto_crop));
        self.sent_crop = Some(self.settings.picture.auto_crop);
        // A crop's for the video it was chosen on (the window keeps its shape).
        (self.region, self.sent_region, self.choosing, self.fit_crop) = (None, None, None, false);
        self.before_crop = None;
        self.fit_video = true;
        self.pending_shot.clear();
        self.check_screen(true);
        engine.send(Command::Screen(self.screen));
        self.sent_screen = Some(self.screen);
        // Serial 0, waiting for the engine's first frame.
        let mut player = Player::new(info.fps);
        player.playing = true;
        player.clock.set_speed(self.settings.speed);
        player.clock.run(true);
        engine.send(Command::Play(true));
        self.sent_enhance = Some(enhance);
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
            step_target: None,
            thumbs,
        });
        self.settings.opened(path);
        let duration = self.media.as_ref().and_then(|m| m.info.duration);
        if let Some(at) = self.settings.resume_at(path).filter(|&at| duration.is_none_or(|d| at < d - 5.0)) {
            self.seek(at);
            let home = self.settings.shortcuts.hint(Act::GoToStart);
            self.say(format!(
                "Picked up at {}{}",
                panel::time(at),
                if home.is_empty() {
                    String::new()
                } else {
                    format!(": {} for the start", home.trim_matches([' ', '(', ')']))
                }
            ));
        }
        self.host.request_redraw();
    }

    /// Notes where the open file was left, for next time.
    fn remember_position(&mut self) {
        let Some(m) = &self.media else { return };
        let pos = m.player.position();
        // Hardly started, or watched to the end: next time it starts at the start.
        let near_end = m.info.duration.is_some_and(|d| pos > d - 20.0 || pos > d * 0.98);
        let at = (pos >= 10.0 && !near_end).then_some(pos);
        let path = m.path.clone();
        self.settings.left_at(&path, at);
    }

    /// Puts `text` up over the video for a moment.
    fn say(&mut self, text: impl Into<String>) {
        self.osd = Some((text.into(), Instant::now()));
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

    /// Shows subtitle track `track` (None: none), remembering the choice when `by_hand`: for
    /// the folder, and for the rest of the playlist when playing it through.
    fn select_subtitles(&mut self, track: Option<usize>, by_hand: bool) {
        let Some(m) = &mut self.media else { return };
        let track = track.filter(|&i| i < m.tracks.subtitles.len());
        m.sub_track = track;
        m.subs.show(track.map(|i| &m.tracks.subtitles[i]), false, &self.settings.subtitles);
        if by_hand {
            let lang = match track {
                None => "off".to_string(),
                Some(i) => m.tracks.subtitles[i].language.as_ref().map_or("on".to_string(), |l| l.code.to_string()),
            };
            if self.list.is_some() {
                self.list_subs = Some(lang.clone());
            }
            self.settings.remember(&m.path, None, Some(lang));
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
        if !m.player.playing && m.player.stepped && !m.player.finished() {
            // Stepped while paused: the sound's put back where the picture is.
            m.player.stepped = false;
            let p = m.player.position();
            self.seek(p);
        }
        let Some(m) = &mut self.media else { return };
        // At the end (or as good as: everything's decoded and the last frame's showing),
        // play starts again from the beginning, whatever the button showed.
        let last = m.info.duration.map(|d| d - 2.0 / m.info.fps.max(1.0));
        if m.player.over(m.info.duration) || m.player.ended && last.is_some_and(|l| m.player.position() >= l) {
            self.seek(0.0);
            let Some(m) = &mut self.media else { return };
            m.player.playing = false;
        }
        let Some(m) = &mut self.media else { return };
        m.player.playing = !m.player.playing;
        m.player.resumed = m.player.playing;
        m.player.clock.run(m.player.playing);
        m.engine.send(Command::Play(m.player.playing));
        if let Some(o) = m.audio.as_ref().and_then(|a| a.output()) {
            o.set_playing(m.player.playing && !m.player.awaiting());
        }
    }

    fn seek(&mut self, secs: f64) {
        self.seek_from(secs, None);
    }

    /// Seeks to `secs`; with `before`, to the last frame before that instead.
    fn seek_from(&mut self, secs: f64, before: Option<f64>) {
        let Some(m) = &mut self.media else { return };
        let secs = secs.clamp(0.0, m.info.duration.unwrap_or(f64::MAX).max(0.0));
        let (serial, stale) = m.player.restart();
        for o in stale {
            let _ = m.engine.free.send(o.slot);
        }
        if before.is_none() {
            m.step_target = None;
        }
        m.player.clock.set(secs);
        m.engine.send(Command::Seek { secs, serial, before });
        if let Some(a) = &m.audio {
            a.seeked();
        }
        self.host.request_redraw();
    }

    /// Another profile's in use: the open file remembers it, and its settings take effect.
    fn profile_changed(&mut self) {
        if let Some(path) = self.media.as_ref().map(|m| m.path.clone()) {
            self.settings.played_with_profile(&path);
        }
        self.check_screen(true);
        self.refresh();
        self.say(format!("Profile: {}", self.settings.profile));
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
        self.peek = false;
        self.pinned = false;
    }

    /// The panel's showing: docked beside the video, or over it in full screen.
    fn panel_open(&self) -> bool {
        if self.host.fullscreen() { self.pinned || self.peek } else { self.settings.show_panel }
    }

    fn open_dialog(&mut self) {
        let (picked, was) = self.paused_for(|| {
            rfd::FileDialog::new()
                .set_title("Open a video")
                .add_filter(
                    "Videos",
                    &[
                        "mkv", "mp4", "m4v", "mov", "avi", "webm", "ts", "m2ts", "mts", "wmv", "flv", "mpg", "mpeg",
                        "vob", "ogv", "3gp",
                    ],
                )
                .add_filter("Playlists", &["m3u8", "m3u"])
                .add_filter("All files", &["*"])
                .pick_file()
        });
        match picked {
            Some(p) => self.open_any(&p),
            None => self.resume(was),
        }
    }

    /// Runs a file dialog paused. It blocks the window's thread while it's up, and playing
    /// on, the sound would run ahead of a picture that's stuck: when it's gone the frames
    /// between would all be passed over, and taken for the GPU not keeping up.
    fn paused_for<T>(&mut self, dialog: impl FnOnce() -> T) -> (T, bool) {
        let was = self.media.as_ref().is_some_and(|m| m.player.playing);
        self.pause();
        (dialog(), was)
    }

    /// Plays on after a dialog, if it was playing before.
    fn resume(&mut self, was: bool) {
        if was && self.media.as_ref().is_some_and(|m| !m.player.playing) {
            self.toggle_play();
        }
    }

    /// A dialog, paused, playing on after.
    fn dialog<T>(&mut self, dialog: impl FnOnce() -> T) -> T {
        let (out, was) = self.paused_for(dialog);
        self.resume(was);
        out
    }

    fn setup_vsr(&mut self) {
        if self.no_gpu.is_some() {
            return;
        }
        let status = self.setup.clone();
        let wake = self.host.wake();
        *status.lock().unwrap() = Some("Starting the download…".into());
        std::thread::spawn(move || {
            let say = |s: &str| {
                *status.lock().unwrap() = Some(s.to_string());
                wake(Wake::Engine);
            };
            let result = sharpsight_vfx::setup::install(None, &say);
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
        let m = self.egui.input(|i| i.modifiers);
        let mods = crate::shortcuts::Mods { ctrl: m.command || m.ctrl, shift: m.shift, alt: m.alt };
        let Some(chord) = crate::shortcuts::chord(e, mods) else { return };
        // The panel's waiting for a key to give a job to.
        if let Some(act) = self.panel.capture.take() {
            if chord != "Escape" {
                self.settings.shortcuts.set(&chord, Some(act));
            }
            self.host.request_redraw();
            return;
        }
        if self.keys.0 != self.settings.shortcuts || self.keys.1.is_empty() {
            self.keys = (self.settings.shortcuts.clone(), self.settings.shortcuts.map());
        }
        if let Some(&act) = self.keys.1.get(&chord) {
            if act == Act::HoldOriginal {
                if !e.repeat && self.hold.is_none() {
                    self.hold = Some(e.physical_key);
                    self.say("Original (unenhanced) while held");
                }
            } else {
                self.act(act);
            }
        }
        self.host.request_redraw();
    }

    /// Opens what's asked for by the user (a file, a folder, a playlist file): a video on its
    /// own, or a folder or playlist into the playlist, played through.
    pub fn open_any(&mut self, path: &Path) {
        crate::watch::keep_out(path);
        if crate::playlist::is_playlist(path) {
            self.load_list(path, true);
        } else if path.is_dir() {
            let at = self.settings.playlist.len();
            self.add_to_list(&[path.to_path_buf()]);
            if self.settings.playlist.len() > at {
                self.settings.show_playlist = true;
                self.play_entry(at, true);
            }
        } else {
            self.list = None;
            self.open(path);
        }
    }

    /// A file dropped on the window: added to the playlist when that's out (and played, if
    /// nothing is), else opened.
    fn dropped(&mut self, path: PathBuf) {
        if self.settings.show_playlist && !self.host.fullscreen() && !crate::playlist::is_playlist(&path) {
            let at = self.settings.playlist.len();
            self.add_to_list(&[path]);
            if self.media.is_none() && self.settings.playlist.len() > at {
                self.play_entry(at, true);
            }
        } else {
            self.open_any(&path);
        }
    }

    /// Adds videos (and folders' and playlists' videos) to the end of the playlist.
    fn add_to_list(&mut self, paths: &[PathBuf]) {
        let videos = crate::playlist::expand(paths);
        let n = videos.len();
        self.settings.playlist.extend(videos.iter().filter_map(|p| p.to_str().map(str::to_owned)));
        if n == 0 {
            self.say("No videos there");
        }
    }

    /// The playlist replaced by a playlist file's; played from the top if `play`.
    fn load_list(&mut self, path: &Path, play: bool) {
        match crate::playlist::read(path) {
            Ok(entries) => {
                self.settings.playlist = entries.iter().filter_map(|p| p.to_str().map(str::to_owned)).collect();
                self.settings.show_playlist = true;
                self.list = None;
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.say(format!("Playlist {name}: {} videos", self.settings.playlist.len()));
                if play && !self.settings.playlist.is_empty() {
                    self.play_entry(0, true);
                }
            }
            Err(e) => self.error = Some(format!("{e:#}")),
        }
    }

    /// Plays the playlist's entry `i`: on through the list after it if `all`.
    fn play_entry(&mut self, i: usize, all: bool) {
        let Some(p) = self.settings.playlist.get(i).map(PathBuf::from) else { return };
        self.open(&p);
        self.list = all.then(|| crate::playlist::Cursor::at(i));
    }

    /// The playlist's entry for the open video: where the list's up to, or else where it is
    /// in the list.
    fn list_here(&self) -> Option<crate::playlist::Cursor> {
        self.list.or_else(|| {
            let path = self.media.as_ref()?.path.to_str()?;
            self.settings.playlist.iter().position(|p| p == path).map(crate::playlist::Cursor::at)
        })
    }

    /// On to the next of the playlist, or back to the one before.
    fn list_step(&mut self, forward: bool) {
        let Some(c) = self.list_here() else {
            if !self.settings.playlist.is_empty() {
                self.play_entry(0, true);
            }
            return;
        };
        let to = if forward { Some(c.next) } else { c.current.unwrap_or(c.next).checked_sub(1) };
        match to.filter(|&i| i < self.settings.playlist.len()) {
            Some(i) => self.play_entry(i, true),
            None if forward => self.say("That was the last in the playlist"),
            None => self.say("That's the first in the playlist"),
        }
    }

    /// Starts choosing a crop (paused), or stops choosing, or uncrops.
    fn crop_or_uncrop(&mut self) {
        if let Some(c) = self.choosing.take() {
            self.osd = None;
            if c.resume {
                self.toggle_play();
            }
        } else if self.region.take().is_some() {
            if let Some(size) = self.before_crop.take() {
                self.host.resize(size);
            }
            self.say("Uncropped");
        } else if let Some(m) = &self.media {
            let resume = m.player.playing;
            if resume {
                self.toggle_play();
            }
            self.choosing = Some(Choosing { from: None, to: None, resume });
        }
        self.host.request_redraw();
    }

    /// Crops to `region` (chosen with the mouse).
    fn crop_to(&mut self, region: [f32; 4]) {
        let resume = self.choosing.take().is_some_and(|c| c.resume);
        self.region = Some(region);
        self.fit_crop = true;
        let p = &mut self.settings.picture;
        (p.zoom, p.pan) = (1.0, (0.0, 0.0));
        let hint = self.settings.shortcuts.hint(Act::Crop);
        self.say(format!("Cropped: drag the picture to look around; Crop again to uncrop{hint}"));
        if resume {
            self.toggle_play();
        }
    }

    /// Fits the window to the picture's shape, keeping about the picture's area, once: a
    /// crop's (when it's made), or a video's just opened (with its first frame, which says
    /// what black bars auto crop takes off).
    fn fit_window(&mut self, central: egui::Rect, ppp: f32) {
        let frame = self.media.as_ref().and_then(|m| m.frame.as_ref());
        let crop = self.fit_crop && frame.is_some_and(|f| f.region.is_some());
        let video = self.fit_video && frame.is_some();
        if !(crop || video) || !self.rect.w.is_finite() || self.rect.h <= 0.0 {
            return;
        }
        self.fit_crop &= !crop;
        self.fit_video = false;
        // Not maximised or full screen, nor zoomed in (the shape's then the user's).
        if self.settings.picture.zoom != 1.0 {
            return;
        }
        let Some(inner) = self.host.resizable_size() else { return };
        let (cw, ch) = (central.width() * ppp, central.height() * ppp);
        let aspect = self.rect.w / self.rect.h;
        // Near enough the shape already (the next in a playlist, say): left as it is.
        if !crop && ((cw / ch) / aspect - 1.0).abs() < 0.03 {
            return;
        }
        let (extra_w, extra_h) = (inner.0 - cw, inner.1 - ch);
        let (mut w, mut h) = ((cw * ch * aspect).sqrt(), (cw * ch / aspect).sqrt());
        if let Some((mw, mh)) = self.host.monitor_size() {
            let k = ((mw * 0.9 - extra_w) / w).min((mh * 0.85 - extra_h) / h).min(1.0);
            (w, h) = (w * k, h * k);
        }
        if crop {
            self.before_crop.get_or_insert(inner);
        }
        self.host.resize((w + extra_w, h + extra_h));
    }

    fn release_hold(&mut self) {
        self.hold = None;
        self.osd = None;
        self.host.request_redraw();
    }

    /// Does what a key (or button) asks.
    pub fn act(&mut self, act: Act) {
        let s = &mut self.settings;
        match act {
            Act::PlayPause => self.toggle_play(),
            Act::BackSmall => self.jump(-1.0),
            Act::ForwardSmall => self.jump(1.0),
            Act::Back => self.jump(-5.0),
            Act::Forward => self.jump(5.0),
            Act::BackLarge => self.jump(-30.0),
            Act::ForwardLarge => self.jump(30.0),
            Act::StepBack => self.step_back(),
            Act::StepForward => self.step_forward(),
            Act::GoToStart => {
                self.seek(0.0);
                self.say("Start");
            }
            Act::PreviousChapter => self.chapter(false),
            Act::NextChapter => self.chapter(true),
            Act::Slower | Act::Faster | Act::NormalSpeed => {
                s.speed = match act {
                    Act::Slower => SPEEDS.iter().rev().copied().find(|&v| v < s.speed - 1e-6).unwrap_or(SPEEDS[0]),
                    Act::Faster => {
                        SPEEDS.iter().copied().find(|&v| v > s.speed + 1e-6).unwrap_or(SPEEDS[SPEEDS.len() - 1])
                    }
                    _ => 1.0,
                };
                let text = format!("Speed {}", speed_label(s.speed));
                self.say(text);
            }
            Act::VolumeUp | Act::VolumeDown => {
                let d = if act == Act::VolumeUp { 0.05 } else { -0.05 };
                s.volume = ((s.volume + d) * 20.0).round().clamp(0.0, 40.0) / 20.0;
                let text = format!("Volume {}%", (s.volume * 100.0).round());
                self.say(text);
            }
            Act::Mute => {
                s.muted = !s.muted;
                let text = if s.muted { "Muted" } else { "Sound on" };
                self.say(text);
            }
            Act::AudioEarlier | Act::AudioLater => {
                let d = if act == Act::AudioLater { 0.01 } else { -0.01 };
                s.audio_delay = ((s.audio_delay + d) * 100.0).round() / 100.0;
                let text = delay_label(s.audio_delay);
                self.say(text);
            }
            Act::Night => {
                s.night = !s.night;
                let text =
                    if s.night { "Night mode: loud parts quieter, quiet parts louder" } else { "Night mode off" };
                self.say(text);
            }
            Act::NextAudio => {
                let next = self.media.as_ref().map(|m| Self::cycle(m.audio_track, m.tracks.audio.len(), false));
                if let Some(n) = next {
                    self.select_audio(n, true);
                    let label = self.media.as_ref().and_then(|m| n.map(|i| m.tracks.audio[i].label.clone()));
                    self.say(format!("Audio: {}", label.unwrap_or_else(|| "none".into())));
                }
            }
            Act::NextSubtitles => {
                let next = self.media.as_ref().map(|m| Self::cycle(m.sub_track, m.tracks.subtitles.len(), true));
                if let Some(n) = next {
                    self.select_subtitles(n, true);
                    let label = self.media.as_ref().and_then(|m| n.map(|i| m.tracks.subtitles[i].label.clone()));
                    self.say(format!("Subtitles: {}", label.unwrap_or_else(|| "none".into())));
                }
            }
            Act::SubtitlesEarlier | Act::SubtitlesLater => {
                let d = if act == Act::SubtitlesLater { 0.1 } else { -0.1 };
                let sub = &mut s.subtitles;
                sub.delay = ((sub.delay + d) * 10.0).round() / 10.0;
                let text = format!("Subtitles {:+.1} s", sub.delay);
                self.say(text);
            }
            Act::Fullscreen => self.toggle_fullscreen(),
            Act::Crop => self.crop_or_uncrop(),
            Act::Loop => {
                s.repeat = !s.repeat;
                let on = s.repeat;
                self.say(if on { "Loop on" } else { "Loop off" });
            }
            Act::Playlist => {
                if self.host.fullscreen() {
                    self.say("The playlist's shown in a window (leave full screen for it)");
                } else {
                    s.show_playlist = !s.show_playlist;
                }
            }
            Act::NextInList => self.list_step(true),
            Act::PreviousInList => self.list_step(false),
            Act::LeaveFullscreen if self.choosing.is_some() => self.crop_or_uncrop(),
            Act::LeaveFullscreen => {
                if self.host.fullscreen() {
                    self.toggle_fullscreen();
                }
            }
            Act::Panel => {
                if self.host.fullscreen() {
                    self.pinned = !(self.pinned || self.peek);
                    self.peek = false;
                } else {
                    s.show_panel = !s.show_panel;
                }
            }
            Act::Vsr => {
                s.enhance.enabled = !s.enhance.enabled;
                let text = if s.enhance.enabled { "Enhancement on" } else { "Enhancement off" };
                self.say(text);
            }
            Act::Compare => s.compare = !s.compare,
            // From a key, while it's held (see `key`); otherwise on and off.
            Act::HoldOriginal => {
                if self.hold.is_some() {
                    self.release_hold();
                } else {
                    use winit::keyboard::{NativeKeyCode, PhysicalKey};
                    self.hold = Some(PhysicalKey::Unidentified(NativeKeyCode::Unidentified));
                    self.say("Original (unenhanced) while held");
                }
            }
            Act::Open => self.open_dialog(),
            Act::Screenshot => {
                if self.media.is_some() {
                    self.pending_shot.push_back(s.shot);
                }
            }
            Act::Export => self.export_this(),
            Act::MarkIn | Act::MarkOut => {
                if self.media.is_some() {
                    let at = self.position();
                    let (from, to) = self.marks;
                    self.marks = if act == Act::MarkIn {
                        (Some(at), to.filter(|&t| t > at))
                    } else {
                        (from.filter(|&f| f < at), Some(at))
                    };
                    let part = self.marks;
                    let t = |s: Option<f64>, or: &str| s.map_or(or.to_string(), crate::export::clock);
                    self.say(format!("Export part: {} to {}", t(part.0, "the start"), t(part.1, "the end")));
                }
            }
            Act::ZoomIn | Act::ZoomOut => {
                let f = if act == Act::ZoomIn { 1.1 } else { 1.0 / 1.1 };
                let p = &mut s.picture;
                p.zoom = (p.zoom * f).clamp(ZOOM.0, ZOOM.1);
                if (p.zoom - 1.0).abs() < 0.04 {
                    p.zoom = 1.0;
                }
                let text = format!("Zoom {:.0}%", p.zoom * 100.0);
                self.say(text);
            }
            Act::ZoomReset => {
                let p = &mut s.picture;
                (p.zoom, p.pan) = (1.0, (0.0, 0.0));
                self.say("Fitted to the window");
            }
            Act::PanLeft | Act::PanRight | Act::PanUp | Act::PanDown => {
                let p = &mut s.picture;
                let step = 0.05 / p.zoom.max(1.0);
                match act {
                    Act::PanLeft => p.pan.0 -= step,
                    Act::PanRight => p.pan.0 += step,
                    Act::PanUp => p.pan.1 -= step,
                    _ => p.pan.1 += step,
                }
                p.pan = (p.pan.0.clamp(-0.5, 0.5), p.pan.1.clamp(-0.5, 0.5));
            }
            Act::NextAspect => {
                let p = &mut s.picture;
                let i = ASPECTS.iter().position(|a| a.1 == p.aspect).map_or(0, |i| (i + 1) % ASPECTS.len());
                p.aspect = ASPECTS[i].1;
                self.say(format!("Shape: {}", ASPECTS[i].0));
            }
            Act::AutoCrop => {
                let p = &mut s.picture;
                p.auto_crop = !p.auto_crop;
                let text = if p.auto_crop { "Black bars cut off (once they're found)" } else { "Black bars kept" };
                self.say(text);
            }
            Act::Quit => self.quit = true,
        }
    }

    fn jump(&mut self, by: f64) {
        let p = self.position();
        let to = (p + by).max(0.0);
        self.seek(to);
        let d = self.media.as_ref().and_then(|m| m.info.duration);
        self.say(match d {
            Some(d) => format!("{} / {}", panel::time(to.min(d)), panel::time(d)),
            None => panel::time(to),
        });
    }

    fn pause(&mut self) {
        if self.media.as_ref().is_some_and(|m| m.player.playing) {
            self.toggle_play();
        }
    }

    /// Pauses, and shows the next frame.
    fn step_forward(&mut self) {
        self.pause();
        let Some(m) = &mut self.media else { return };
        m.player.stepped = true;
        if m.player.queued() <= m.player.steps as usize {
            m.engine.send(Command::Step);
        }
        m.player.steps += 1;
    }

    /// Pauses, and shows the frame before.
    fn step_back(&mut self) {
        self.pause();
        let Some(m) = &mut self.media else { return };
        let rate = m.frame.as_ref().and_then(|f| f.rate).unwrap_or(m.info.fps);
        let frame = 1.0 / if rate > 1.0 { rate } else { 25.0 };
        // Pressed again before the last one's shown: on from where that's going.
        let base = m.step_target.filter(|_| m.player.awaiting()).unwrap_or_else(|| m.player.position());
        if base < frame * 0.5 {
            return;
        }
        let target = (base - frame).max(0.0);
        m.step_target = Some(target);
        m.player.stepped = true;
        self.seek_from(target, Some(base));
    }

    fn position(&self) -> f64 {
        self.media.as_ref().map_or(0.0, |m| m.player.position())
    }

    /// Takes what the engine has made, and puts what's due on screen.
    /// Frames are drawn when they're due (variable refresh), not every refresh.
    fn paced_by_frames(&self) -> bool {
        self.settings.variable_refresh && self.media.as_ref().is_some_and(|m| m.player.playing && !m.player.awaiting())
    }

    /// When to draw next, pacing by frames: as long before the next is due as drawing
    /// takes, so it's presented on time (None: when the engine sends one).
    fn next_due(&self) -> Option<Instant> {
        let due = self.media.as_ref()?.player.next_due()?;
        // The player takes frames up to 2 ms early.
        let lead = Duration::from_secs_f32(self.draw_ms.clamp(0.0, 1.8) / 1000.0);
        Some(due.checked_sub(lead).unwrap_or(due))
    }

    /// Takes what the engine's sent.
    fn receive_frames(&mut self) {
        let Some(m) = &mut self.media else { return };
        while let Ok(ev) = m.engine.events.try_recv() {
            match ev {
                EngineEvent::Frame(out) => {
                    // An in-between's timings are the real frame's after it.
                    if !out.generated {
                        self.stats.processed(out.info.stages);
                        // Passed over, too late to show: dropped, as far as anyone watching
                        // can tell.
                        self.stats.dropped += u64::from(out.info.skipped);
                        for _ in 0..out.info.skipped.min(64) {
                            self.skips.push_back(Instant::now());
                        }
                    }
                    // What's done about fields changed (film found, say): said over the video.
                    let was = m.frame.as_ref().map(|f| f.fields.clone());
                    if was.is_some_and(|w| w != out.info.fields)
                        && let Some(f) = &out.info.fields
                    {
                        self.osd = Some((f.to_string(), Instant::now()));
                    }
                    m.frame = Some(out.info.clone());
                    if let Some(stale) = m.player.push(*out) {
                        let _ = m.engine.free.send(stale.slot);
                    }
                }
                EngineEvent::End { serial } => {
                    log::info!("the engine's at the end (serial {serial}, playing {})", m.player.serial);
                    m.player.end(serial);
                }
                EngineEvent::Error(e) => self.error = Some(e),
            }
        }
    }

    /// Whether the GPU's not keeping up: frames passed over, three a second or more, over
    /// the last few seconds.
    fn behind(&self) -> bool {
        self.skips.iter().filter(|t| t.elapsed() < BEHIND_OVER).count() as f64 >= 3.0 * BEHIND_OVER.as_secs_f64()
    }

    /// Says so, once a video, when the GPU's not keeping up and Auto's off (it would step
    /// down by itself).
    fn say_if_behind(&mut self) {
        while self.skips.front().is_some_and(|t| t.elapsed() >= BEHIND_OVER) {
            self.skips.pop_front();
        }
        let e = &self.settings.enhance;
        if !self.behind_said && e.enabled && !e.auto && self.behind() {
            self.behind_said = true;
            log::info!("the GPU's not keeping up: {} frames passed over in {:?}", self.skips.len(), BEHIND_OVER);
            self.osd = Some((
                "Dropping frames: the GPU can't keep up with these settings. Auto, in the panel, finds the best \
                 it can"
                    .into(),
                // Up longer than most (it's longer to read).
                Instant::now() + Duration::from_secs(4),
            ));
        }
    }

    fn take_frames(&mut self) {
        self.receive_frames();
        self.say_if_behind();
        // Half a refresh's slack before dropping a frame, at a fixed refresh rate (in the
        // video's seconds); none with variable refresh, which draws as each is due.
        let slack = if self.paced_by_frames() {
            0.0
        } else {
            0.5 * self.settings.speed.max(0.01) / self.host.refresh_hz().max(1.0)
        };
        let Some(m) = &mut self.media else { return };
        m.player.slack = slack;
        // The sound's the clock, while there's some to go by. Sound that's stopped moving
        // (a device still saying it has some queued at the very end) isn't: the picture
        // goes on by the wall clock from there.
        if !m.player.playing || m.player.awaiting() {
            self.sound_seen = None;
        }
        if m.player.playing
            && !m.player.awaiting()
            && let Some(p) = m.audio.as_ref().and_then(|a| a.position())
        {
            let now = Instant::now();
            let moving = match self.sound_seen {
                Some((was, since)) if was == p => now.duration_since(since) < SOUND_STALLED,
                _ => {
                    self.sound_seen = Some((p, now));
                    true
                }
            };
            if moving {
                m.player.clock.set(p);
            }
        }
        if m.player.clock.speed != self.settings.speed {
            m.player.clock.set_speed(self.settings.speed);
        }
        // Frames the GPU's done copying go back to the engine.
        self.display.poll();
        let tick = m.player.tick();
        // Where playback is, so the engine passes over frames already too late to show.
        let playing = m.player.playing && !m.player.awaiting() && m.player.clock.running;
        m.engine.playhead.set(playing.then(|| (m.player.serial, m.player.clock.now())));
        if let Some(a) = &mut m.audio {
            a.prefer(self.settings.passthrough, self.settings.speed, m.player.position());
            if let Some(o) = a.output() {
                o.set_volume(self.settings.volume);
                o.set_muted(self.settings.muted || self.force_mute);
                o.set_speed(self.settings.speed);
                o.set_delay(self.settings.audio_delay);
                o.set_night(self.settings.night);
                // Held till the picture's there (after opening or a seek).
                o.set_playing(m.player.playing && !m.player.awaiting());
            }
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
            let shared = match &cur.slot.enhanced {
                Some(enhanced) => self.display.upload(enhanced, cur.slot.source.as_ref()),
                None => false,
            };
            // Uploaded: the memory can be filled again (once the GPU's copied it, if shared).
            let slot = std::mem::take(&mut cur.slot);
            if shared {
                let free = m.engine.free.clone();
                self.display.after_gpu(move || {
                    let _ = free.send(slot);
                });
            } else {
                let _ = m.engine.free.send(slot);
            }
            if m.player.playing {
                self.stats.shown();
                self.shown_pts = Some(cur.pts);
                self.last_new = (Instant::now(), false);
            }
        }
        if !m.player.playing {
            self.last_new = (Instant::now(), false);
        } else if !self.last_new.1 && self.last_new.0.elapsed() > STUCK {
            self.last_new.1 = true;
            log::warn!(
                "playing, but nothing new shown for {:.1} s: {}; duration {:?} fps {:.3}; sound {:?} (stalled {:?}); \
                 frame gen {}; speed {}",
                self.last_new.0.elapsed().as_secs_f64(),
                m.player.describe(),
                m.info.duration,
                m.info.fps,
                m.audio.as_ref().map(|a| (a.position(), a.output().map(|o| o.stats()))),
                self.sound_seen.map(|(p, t)| (p, t.elapsed().as_secs_f64())),
                self.settings.enhance.frame_gen.enabled,
                self.settings.speed,
            );
        }
        if m.player.playing && m.player.over(m.info.duration) {
            log::info!("the end, at {:.3}: {}", m.player.clock.now(), m.player.describe());
            if !m.player.finished() {
                log::warn!(
                    "playback stopped {:.2} s past the end, at {:.2}",
                    m.player.clock.now() - m.info.duration.unwrap_or(0.0),
                    m.player.clock.now()
                );
            }
            if self.list.is_some() {
                // The playlist goes on (or, looping, round again) from redraw.
                self.list_ended = true;
            } else if self.settings.repeat {
                self.seek(0.0);
                return;
            }
            let Some(m) = &mut self.media else { return };
            m.player.playing = false;
            m.player.clock.run(false);
            m.engine.send(Command::Play(false));
        }
    }

    /// Takes the screenshot asked for, once its pictures are on the display.
    fn screenshot(&mut self) {
        let Some(&kind) = self.pending_shot.front() else { return };
        let Some(m) = &self.media else {
            self.pending_shot.clear();
            return;
        };
        // VSR not changing the picture: what's shown is the original.
        let same = m.frame.as_ref().is_some_and(|f| !f.enhanced);
        let original = if kind.needs_original() && !same {
            match self.display.picture(true) {
                Some(p) => Some(p),
                // Asked of the engine (see `send_changes`); taken when it's here.
                None => return,
            }
        } else {
            None
        };
        self.pending_shot.pop_front();
        let at = m.player.position();
        let path = m.path.clone();
        let result = (|| -> Result<PathBuf> {
            let enhanced = self.display.picture(false).ok_or_else(|| anyhow::anyhow!("nothing on screen"))??;
            let original = original.transpose()?;
            let original = if same { Some(&enhanced) } else { original.as_ref() };
            let sharpen = if self.settings.enhance.enabled { self.settings.enhance.sharpen } else { 0.0 };
            let look = crate::shot::Look { sharpen, turns: m.info.turns };
            let folder = self.settings.shot_folder.clone().unwrap_or_else(crate::shot::default_folder);
            crate::shot::take(kind, &enhanced, original, look, &folder, &path, at)
        })();
        match result {
            Ok(p) => {
                log::info!("screenshot saved to {}", p.display());
                let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                self.say(format!("Screenshot saved: {name}"));
            }
            Err(e) => {
                log::warn!("screenshot: {e:#}");
                self.say(format!("Screenshot failed: {e:#}"));
            }
        }
    }

    /// The thumbnail for where the pointer's over the seek bar (as last drawn), as a
    /// texture: (its time, the texture, its size).
    fn thumb(&mut self) -> Option<(f64, egui::TextureId, egui::Vec2)> {
        let at = self.panel.hover_at?;
        let t = self.media.as_mut()?.thumbs.as_mut()?.get(at)?;
        let key = (t.pts.to_bits(), t.width as u64);
        if self.thumb_tex.as_ref().is_none_or(|(_, k)| *k != key) {
            let image = egui::ColorImage::from_rgba_unmultiplied([t.width as usize, t.height as usize], &t.rgba);
            let tex = self.egui.load_texture("thumbnail", image, egui::TextureOptions::LINEAR);
            self.thumb_tex = Some((tex, key));
        }
        let (tex, _) = self.thumb_tex.as_ref()?;
        Some((t.pts, tex.id(), egui::vec2(t.width as f32, t.height as f32)))
    }

    pub fn redraw(&mut self) -> Result<()> {
        let started = Instant::now();
        crate::watch::window(crate::watch::Step::TakingFrames);
        self.take_frames();
        crate::watch::window(crate::watch::Step::Panel);
        if std::mem::take(&mut self.list_ended)
            && let Some(c) = self.list
        {
            if c.next < self.settings.playlist.len() {
                self.play_entry(c.next, true);
            } else if self.settings.repeat && !self.settings.playlist.is_empty() {
                self.play_entry(0, true);
            } else {
                self.list = None;
                self.say("End of the playlist");
            }
        }
        self.screenshot();
        let wake = self.host.wake();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || wake(Wake::Export));
        self.exports.pump(&wake);

        let mut raw = self.host.take_input();
        // The window was moved by dragging the picture: the system had the mouse, so its
        // button's let go here (or the picture would go on being dragged).
        if std::mem::take(&mut self.moved_window)
            && let Some(pos) = self.egui.input(|i| i.pointer.latest_pos())
        {
            raw.events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed: false,
                modifiers: egui::Modifiers::NONE,
            });
        }
        let mut actions = Vec::new();
        let summary = self.stats.summary();
        let setup = self.setup.lock().unwrap().clone();
        let update = self.update.lock().unwrap().clone();
        let fullscreen = self.host.fullscreen();
        let mut central = egui::Rect::NOTHING;
        let mut wipe_drag: Option<f32> = None;
        let mut double_clicked = false;
        let video_rect = self.rect_points;
        let zoomed = self.settings.picture.zoom != 1.0 || self.settings.picture.pan != (0.0, 0.0);
        let mut pan_drag = egui::Vec2::ZERO;
        let mut move_window = false;
        let mut crop_drag = egui::Vec2::ZERO;
        let mut choosing = self.choosing;
        let mut chose: Option<(egui::Pos2, egui::Pos2)> = None;
        let cropped = self.region.is_some();
        let mut wheel = (0.0f32, false);
        let osd = self.osd.as_ref().filter(|(_, t)| t.elapsed() < OSD_FOR).map(|(s, t)| (s.clone(), t.elapsed()));
        let thumb = self.thumb();
        let panel_open = self.panel_open();
        let output = {
            let list_here = self.list_here();
            let view = panel::View {
                list_current: list_here.and_then(|c| c.current),
                list_playing: self.list.is_some(),
                crop: match (self.choosing, self.region) {
                    (Some(_), _) => panel::CropView::Choosing,
                    (None, Some(_)) => panel::CropView::Cropped,
                    (None, None) => panel::CropView::None,
                },
                video: self.media.as_ref().map(|m| &m.info),
                target: self.media.as_ref().map(|_| self.target),
                frame: self.media.as_ref().and_then(|m| m.frame.as_ref()),
                summary: &summary,
                dropped: self.stats.dropped,
                late: self.stats.late,
                behind: self.behind(),
                playing: self.media.as_ref().is_some_and(|m| m.player.playing),
                position: self.position(),
                error: self.error.as_deref(),
                no_gpu: self.no_gpu.as_deref(),
                setup: setup.as_deref(),
                update: update.as_ref(),
                registered: self.registered,
                fullscreen,
                tracks: self.media.as_ref().map(|m| &m.tracks),
                audio_track: self.media.as_ref().and_then(|m| m.audio_track),
                sub_track: self.media.as_ref().and_then(|m| m.sub_track),
                sub2_track: self.media.as_ref().and_then(|m| m.sub2_track),
                subs_error: self.media.as_ref().and_then(|m| m.subs.error.as_deref()),
                subs_ms: self.media.as_ref().filter(|m| m.subs.showing()).map(|m| m.subs.draw_ms),
                bars: self.media.as_ref().and_then(|m| m.frame.as_ref()).and_then(|f| f.bars),
                has_sound: self.media.as_ref().is_some_and(|m| m.audio.is_some()),
                bitstreaming: self.media.as_ref().and_then(|m| m.audio.as_ref()?.bitstreaming()),
                display: self.display_state,
                thumb,
                panel_open,
                source: self.media.as_ref().map(|m| panel::SourceView {
                    chosen: self.settings.file_source(&m.path),
                    guess: Family::guess(&m.info.codec_name, m.info.bits_per_pixel),
                }),
                export: panel::ExportView {
                    marks: self.marks,
                    rows: self.exports.rows(),
                    hdr: self.media.as_ref().and_then(|m| m.frame.as_ref()).is_some_and(|f| f.hdr_source),
                    list_len: self.settings.playlist.len(),
                    codecs: self.codecs.clone(),
                },
            };
            let settings = &mut self.settings;
            let state = &mut self.panel;
            let wipe = self.wipe;
            let (peek, pinned) = (&mut self.peek, self.pinned);
            let (over_panel, over_bar) = (&mut self.over_panel, &mut self.over_bar);
            let compare = settings.compare && self.hold.is_none();
            let enhanced = view.frame.is_some_and(|f| f.enhanced);
            self.egui.run_ui(raw, |ui| {
                if fullscreen {
                    let mut o = Overlays { peek, pinned, panel: over_panel, bar: over_bar };
                    o.show(ui, &view, settings, state, &mut actions);
                } else {
                    egui::Panel::bottom("controls").show(ui, |ui| {
                        panel::controls(ui, &view, settings, state, &mut actions);
                    });
                    if settings.show_playlist {
                        egui::Panel::left("playlist").default_size(280.0).resizable(true).show(ui, |ui| {
                            panel::playlist(ui, &view, settings, state, &mut actions);
                        });
                    }
                    if settings.show_panel {
                        egui::Panel::right("enhance").default_size(PANEL_WIDTH).resizable(true).show(ui, |ui| {
                            panel::enhance(ui, &view, settings, state, &mut actions);
                        });
                    }
                }
                egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
                    central = ui.max_rect();
                    let r = ui.allocate_rect(central, egui::Sense::click_and_drag());
                    double_clicked = r.double_clicked() && choosing.is_none();
                    if r.clicked() && !compare && choosing.is_none() {
                        actions.push(Action::TogglePlay);
                    }
                    if let Some(c) = &mut choosing {
                        // Choosing a crop: dragged across.
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
                        if r.drag_started() {
                            c.from = ui.input(|i| i.pointer.press_origin()).or(r.interact_pointer_pos());
                        }
                        if r.dragged()
                            && let Some(p) = r.interact_pointer_pos()
                        {
                            c.to = Some(p);
                        }
                        if r.drag_stopped()
                            && let (Some(a), Some(b)) = (c.from, c.to)
                        {
                            chose = Some((a, b));
                        }
                        let painter = ui.painter();
                        let dim = egui::Color32::from_black_alpha(150);
                        match (c.from, c.to) {
                            (Some(a), Some(b)) if r.dragged() && video_rect.is_positive() => {
                                let sel = egui::Rect::from_two_pos(a, b).intersect(video_rect);
                                let v = video_rect;
                                for part in [
                                    egui::Rect::from_min_max(v.min, egui::pos2(v.max.x, sel.min.y)),
                                    egui::Rect::from_min_max(egui::pos2(v.min.x, sel.max.y), v.max),
                                    egui::Rect::from_min_max(
                                        egui::pos2(v.min.x, sel.min.y),
                                        egui::pos2(sel.min.x, sel.max.y),
                                    ),
                                    egui::Rect::from_min_max(
                                        egui::pos2(sel.max.x, sel.min.y),
                                        egui::pos2(v.max.x, sel.max.y),
                                    ),
                                ] {
                                    painter.rect_filled(part, 0.0, dim);
                                }
                                painter.rect_stroke(sel, 0.0, (1.5, egui::Color32::WHITE), egui::StrokeKind::Outside);
                            }
                            _ => {}
                        }
                        let area = if video_rect.is_positive() { video_rect.intersect(central) } else { central };
                        let text = "Drag across the part of the picture to crop to (Esc: cancel)";
                        let galley =
                            painter.layout_no_wrap(text.into(), egui::FontId::proportional(18.0), egui::Color32::WHITE);
                        let pos = egui::pos2(area.center().x - galley.size().x / 2.0, area.top() + 20.0);
                        let bg = egui::Rect::from_min_size(pos, galley.size()).expand2(egui::vec2(10.0, 6.0));
                        painter.rect_filled(bg, 6.0, dim);
                        painter.galley(pos, galley, egui::Color32::WHITE);
                    } else if !compare && cropped && r.dragged() {
                        // Cropped: dragged to look around the picture.
                        crop_drag += r.drag_delta();
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    } else if !compare && zoomed && r.dragged() {
                        pan_drag += r.drag_delta();
                        ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                    } else if !compare && !fullscreen && r.drag_started_by(egui::PointerButton::Primary) {
                        // Neither cropped nor zoomed: the picture moves the window.
                        move_window = true;
                    }
                    if r.hovered() {
                        let (dy, ctrl) = ui.input(|i| {
                            let dy: f32 = i
                                .events
                                .iter()
                                .map(|e| if let egui::Event::MouseWheel { delta, .. } = e { delta.y } else { 0.0 })
                                .sum();
                            (dy, i.modifiers.command)
                        });
                        if dy != 0.0 {
                            wheel = (dy, ctrl);
                        }
                    }
                    if compare && video_rect.is_positive() && view.video.is_some() {
                        let fit = video_rect;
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
                    if let Some((text, age)) = &osd {
                        // Over the video's top left, fading out at the end.
                        let fade = 1.0 - ((age.as_secs_f32() - (OSD_FOR.as_secs_f32() - 0.4)) / 0.4).clamp(0.0, 1.0);
                        let area = if video_rect.is_positive() { video_rect.intersect(central) } else { central };
                        let painter = ui.painter();
                        let font = egui::FontId::proportional(20.0);
                        let white = egui::Color32::WHITE.gamma_multiply(fade);
                        let galley = painter.layout(text.clone(), font, white, (area.width() - 60.0).max(100.0));
                        let pos = area.min + egui::vec2(20.0, 20.0);
                        let bg = egui::Rect::from_min_size(pos, galley.size()).expand2(egui::vec2(10.0, 6.0));
                        painter.rect_filled(bg, 6.0, egui::Color32::from_black_alpha((170.0 * fade) as u8));
                        painter.galley(pos, galley, white);
                    }
                    if let Some(why) = view.no_gpu {
                        no_gpu(ui, central, why);
                    } else if view.video.is_none() {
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
        self.choosing = choosing.filter(|_| self.choosing.is_some());
        if let Some((a, b)) = chose
            && video_rect.is_positive()
            && let Some(m) = &self.media
        {
            let at = |p: egui::Pos2| {
                ((p.x - video_rect.left()) / video_rect.width(), (p.y - video_rect.top()) / video_rect.height())
            };
            match crate::crop::chosen(at(a), at(b), m.info.turns, self.crop) {
                Some(r) => self.crop_to(r),
                // Too small: try again.
                None => self.choosing = self.choosing.map(|c| Choosing { from: None, to: None, ..c }),
            }
        }
        if crop_drag != egui::Vec2::ZERO
            && video_rect.is_positive()
            && let (Some(r), Some(m)) = (self.region, &self.media)
        {
            let d = (crop_drag.x / video_rect.width(), crop_drag.y / video_rect.height());
            self.region = Some(crate::crop::dragged(r, crate::crop::unturn_move(d, m.info.turns)));
        }
        if move_window {
            self.host.drag_window();
            self.moved_window = true;
        }
        if pan_drag != egui::Vec2::ZERO && video_rect.is_positive() {
            let p = &mut self.settings.picture;
            p.pan.0 = (p.pan.0 - pan_drag.x / video_rect.width()).clamp(-0.5, 0.5);
            p.pan.1 = (p.pan.1 - pan_drag.y / video_rect.height()).clamp(-0.5, 0.5);
        }
        match wheel {
            (dy, true) if dy != 0.0 => self.act(if dy > 0.0 { Act::ZoomIn } else { Act::ZoomOut }),
            (dy, false) if dy != 0.0 => self.act(if dy > 0.0 { Act::VolumeUp } else { Act::VolumeDown }),
            _ => {}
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
                Action::Register => {
                    match std::env::current_exe().map_err(anyhow::Error::from).and_then(|e| {
                        crate::register::register(&e)?;
                        Ok(e)
                    }) {
                        Ok(e) => {
                            self.registered = crate::register::registered(&e);
                            crate::register::open_default_apps();
                        }
                        Err(e) => self.say(format!("Couldn't offer Sharpsight for video files: {e:#}")),
                    }
                }
                Action::DefaultApps => crate::register::open_default_apps(),
                Action::Unregister => {
                    if let Err(e) = crate::register::unregister() {
                        self.say(format!("Couldn't stop offering Sharpsight: {e:#}"));
                    }
                    self.registered = false;
                }
                Action::SkipUpdate(v) => {
                    self.settings.skip_version = Some(v);
                    *self.update.lock().unwrap() = None;
                }
                Action::Act(a) => self.act(a),
                Action::OpenPath(p) => self.open_any(&p),
                Action::PlayEntry(i, all) => self.play_entry(i, all),
                Action::AddToList => {
                    let mut exts: Vec<&str> = crate::playlist::VIDEOS.to_vec();
                    exts.extend(["m3u8", "m3u"]);
                    let picked = self.dialog(|| {
                        rfd::FileDialog::new()
                            .set_title("Add to the playlist")
                            .add_filter("Videos and playlists", &exts)
                            .add_filter("All files", &["*"])
                            .pick_files()
                    });
                    if let Some(files) = picked {
                        self.add_to_list(&files);
                    }
                }
                Action::AddFolderToList => {
                    if let Some(dir) =
                        self.dialog(|| rfd::FileDialog::new().set_title("Add a folder's videos").pick_folder())
                    {
                        self.add_to_list(&[dir]);
                    }
                }
                Action::AddOpenToList => {
                    if let Some(p) = self.media.as_ref().map(|m| m.path.clone()) {
                        self.add_to_list(&[p]);
                    }
                }
                Action::OpenList => {
                    let picked = self.dialog(|| {
                        rfd::FileDialog::new()
                            .set_title("Open a playlist")
                            .add_filter("Playlists", &["m3u8", "m3u"])
                            .pick_file()
                    });
                    if let Some(p) = picked {
                        self.load_list(&p, self.media.is_none());
                    }
                }
                Action::SaveList => {
                    let picked = self.dialog(|| {
                        rfd::FileDialog::new()
                            .set_title("Save the playlist")
                            .set_file_name("Playlist.m3u8")
                            .add_filter("Playlist", &["m3u8", "m3u"])
                            .save_file()
                    });
                    if let Some(p) = picked {
                        let entries: Vec<PathBuf> = self.settings.playlist.iter().map(PathBuf::from).collect();
                        match crate::playlist::write(&p, &entries) {
                            Ok(()) => self.say(format!("Saved the playlist ({} videos)", entries.len())),
                            Err(e) => self.error = Some(format!("{e:#}")),
                        }
                    }
                }
                Action::ClearList => {
                    self.settings.playlist.clear();
                    self.list = None;
                }
                Action::RemoveEntry(i) if i < self.settings.playlist.len() => {
                    self.settings.playlist.remove(i);
                    if let Some(c) = &mut self.list {
                        c.removed(i);
                    }
                }
                Action::RemoveEntry(_) => {}
                Action::MoveEntry(from, to) if from < self.settings.playlist.len() => {
                    let at = crate::playlist::move_entry(&mut self.settings.playlist, from, to);
                    if let Some(c) = &mut self.list {
                        c.moved(from, at);
                    }
                }
                Action::MoveEntry(..) => {}
                Action::Profile(name) => {
                    if self.settings.use_profile(&name) {
                        self.profile_changed();
                    }
                }
                Action::NewProfile(name) => {
                    if self.settings.new_profile(&name) {
                        self.profile_changed();
                    }
                }
                Action::RenameProfile(name) => {
                    if self.settings.rename_profile(&name) {
                        self.say(format!("Profile renamed: {name}"));
                    }
                }
                Action::SourceType(f) => {
                    if let Some(m) = &self.media {
                        let path = m.path.clone();
                        self.settings.set_file_source(&path, f);
                        let label = f.map_or("Auto".to_string(), |f| format!("{} for this video", f.label()));
                        self.say(format!("Source type: {label}"));
                    }
                }
                Action::SaveProfile => {
                    self.settings.store_profile();
                    self.settings.save();
                    self.say(format!("Saved {}", self.settings.profile));
                }
                Action::RevertProfile => {
                    self.settings.revert_profile();
                    self.refresh();
                    self.say(format!("{}: back to as saved", self.settings.profile));
                }
                Action::DeleteProfile => {
                    let gone = self.settings.profile.clone();
                    if self.settings.delete_profile() {
                        self.profile_changed();
                        self.say(format!("Deleted \"{gone}\"; now {}", self.settings.profile));
                    }
                }
                Action::ForgetPositions => {
                    self.settings.positions.clear();
                    self.say("Forgot where every file was left");
                }
                Action::ExportThis => self.export_this(),
                Action::ExportList => {
                    let list: Vec<PathBuf> = self.settings.playlist.iter().map(PathBuf::from).collect();
                    for p in &list {
                        self.queue_export(p, (None, None), None);
                    }
                    self.say(format!("{} videos added to the exports", list.len()));
                }
                Action::SetMarks(a, b) => self.marks = (a, b),
                Action::CancelExport(i) => self.exports.cancel(i),
                Action::RemoveExport(i) => self.exports.remove(i),
                Action::RetryExport(i) => self.exports.retry(i),
                Action::ClearExports => self.exports.clear_finished(),
                Action::ChooseExportFolder => {
                    let start = self.settings.export.folder();
                    if let Some(d) =
                        self.dialog(|| rfd::FileDialog::new().set_title("Export to").set_directory(start).pick_folder())
                    {
                        self.settings.export.folder = Some(d);
                    }
                }
                Action::ChooseShotFolder => {
                    let start = self.settings.shot_folder.clone().unwrap_or_else(crate::shot::default_folder);
                    if let Some(d) = self.dialog(|| {
                        rfd::FileDialog::new().set_title("Save screenshots to").set_directory(start).pick_folder()
                    }) {
                        self.settings.shot_folder = Some(d);
                    }
                }
                Action::OpenFolder(dir, file) => crate::export::open_folder(&dir, file.as_deref()),
            }
        }

        // The video's rectangle, in physical pixels.
        let ppp = output.pixels_per_point;
        self.place_video(central, ppp);
        self.fit_window(central, ppp);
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
        // Held for the original: the wipe past the right edge, so it's all original.
        let wipe = if self.hold.is_some() && self.rect.w > 0.0 {
            Some(self.rect.x + self.rect.w + 8.0)
        } else {
            (self.settings.compare && self.rect.w > 0.0).then(|| (self.rect.x + self.rect.w * self.wipe).round())
        };
        if let Some(pts) = self.shown_pts {
            self.grain_seed = (pts * 1000.0).round() as i64 as u32;
        }
        let enhance = &self.settings.enhance;
        self.display.draw(&Frame {
            rect: self.rect,
            crop: self.crop,
            turns: self.media.as_ref().map_or(0, |m| m.info.turns),
            wipe,
            sharpen: if enhance.enabled { enhance.sharpen } else { 0.0 },
            grain: if enhance.enabled { enhance.grain } else { 0.0 },
            grain_seed: self.grain_seed,
            egui: &primitives,
            egui_textures: &output.textures_delta,
            pixels_per_point: ppp,
        })?;
        // Not counting the wait for the display's refresh (with vsync, most of it).
        let drawn = started.elapsed().saturating_sub(self.display.waited).as_secs_f32() * 1000.0;
        self.stats.displayed(drawn);
        self.draw_ms += (drawn.min(10.0) - self.draw_ms) * 0.1;
        if let (Some(pts), Some(m)) = (self.shown_pts.take(), &self.media) {
            let late = (m.player.clock.now() - pts) / m.player.clock.speed.max(0.01);
            self.stats.paced(late as f32 * 1000.0);
        }

        let delay = output.viewport_output.get(&egui::ViewportId::ROOT).map(|v| v.repaint_delay);
        if delay.is_some_and(|d| d.is_zero())
            || setup.is_some()
            || self.pending_target.is_some()
            || self.media.as_ref().is_some_and(|m| m.subs.waiting())
            || (self.media.as_ref().is_some_and(|m| m.player.playing) && !self.paced_by_frames())
            || self.osd.as_ref().is_some_and(|(_, t)| t.elapsed() < OSD_FOR)
            || !self.pending_shot.is_empty()
        {
            self.host.request_redraw();
        }
        if matches!(self.host, Host::Window { .. }) && self.last_save.elapsed().as_secs() >= 5 {
            self.remember_position();
            self.settings.save();
            self.last_save = Instant::now();
        }
        Ok(())
    }

    /// Works out where the video goes in `central` (points; `ppp` pixels a point): its
    /// shape, crop, zoom and pan. Sets `rect`, `crop`, `target` and `rect_points`.
    fn place_video(&mut self, central: egui::Rect, ppp: f32) {
        self.rect = Rect::default();
        self.rect_points = egui::Rect::NOTHING;
        let Some(m) = &self.media else { return };
        if !central.is_positive() {
            return;
        }
        let area = Rect {
            x: central.left() * ppp,
            y: central.top() * ppp,
            w: central.width() * ppp,
            h: central.height() * ppp,
        };
        let p = &self.settings.picture;
        // A frame made from a crop is all shown (its shape is the crop's).
        let made_from = m.frame.as_ref().and_then(|f| f.region);
        // Black bars cut off, as fractions of the picture.
        self.crop = match (p.auto_crop && made_from.is_none(), m.frame.as_ref()) {
            (true, Some(f)) if f.bars.is_some_and(|b| !b.is_none()) => {
                let b = f.bars.expect("checked");
                let (w, h) = (f.source_size.0.max(1) as f32, f.source_size.1.max(1) as f32);
                let (l, t) = (b.left as f32 / w, b.top as f32 / h);
                let (cw, ch) = (1.0 - (b.left + b.right) as f32 / w, 1.0 - (b.top + b.bottom) as f32 / h);
                if cw > 0.2 && ch > 0.2 { [l, t, cw, ch] } else { [0.0, 0.0, 1.0, 1.0] }
            }
            _ => [0.0, 0.0, 1.0, 1.0],
        };
        // Steadying: a window inside that, moved with the shake (the offset's a fraction of
        // the whole picture).
        if let Some([ox, oy, margin]) = m.frame.as_ref().and_then(|f| f.steady).filter(|_| made_from.is_none()) {
            let [l, t, w, h] = self.crop;
            self.crop = [l + w * margin + ox, t + h * margin + oy, w * (1.0 - 2.0 * margin), h * (1.0 - 2.0 * margin)];
        }
        let c = self.crop;
        // The crop and the aspect are the file's way up; the rectangle's as shown.
        let side = m.info.turns % 2 == 1;
        let aspect = p.aspect.unwrap_or(m.info.aspect) as f32 * c[2] / c[3] * made_from.map_or(1.0, |r| r[2] / r[3]);
        let fit = Rect::fit(area, if side { 1.0 / aspect } else { aspect });
        let (w, h) = ((fit.w * p.zoom).round().max(1.0), (fit.h * p.zoom).round().max(1.0));
        let (cx, cy) = (area.x + area.w / 2.0 - p.pan.0 * w, area.y + area.h / 2.0 - p.pan.1 * h);
        self.rect = Rect { x: (cx - w / 2.0).round(), y: (cy - h / 2.0).round(), w, h };
        self.rect_points = egui::Rect::from_min_size(
            egui::pos2(self.rect.x / ppp, self.rect.y / ppp),
            egui::vec2(self.rect.w / ppp, self.rect.h / ppp),
        );
        // VSR makes the whole picture at the scale shown (so the part shown is 1:1), but
        // not more than twice the window's area's size (zoomed far in, it's scaled up after).
        let (sw, sh) = if side { (h, w) } else { (w, h) };
        let (fw, fh) = (sw / c[2], sh / c[3]);
        let k = (2.0 * area.w / w).min(2.0 * area.h / h).min(1.0);
        let target = ((fw * k).round() as u32, (fh * k).round() as u32);
        if target != self.target {
            log::debug!(
                "video area {:.0}x{:.0} points at {ppp} pixels a point; shown {:.0}x{:.0} pixels; target {}x{}",
                central.width(),
                central.height(),
                w,
                h,
                target.0,
                target.1
            );
        }
        self.target = target;
    }

    /// Looks at the display (every couple of seconds, or `now`): whether it's in HDR mode,
    /// how bright it is, and so how HDR video's to be shown.
    fn check_screen(&mut self, now: bool) {
        let speed = self.settings.speed;
        if !now && self.screen_checked.is_some_and(|(t, s)| t.elapsed() < Duration::from_secs(2) && s == speed) {
            return;
        }
        self.screen_checked = Some((Instant::now(), speed));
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
            // Played faster, each frame's on screen for fewer refreshes.
            refresh_hz: self.host.refresh_hz() / self.settings.speed.max(0.1),
            speed: self.settings.speed.max(0.1),
        };
    }

    /// In full screen, with the option on: the display switched to a refresh rate that's a
    /// whole multiple of the video's frame rate, where it has one (see refresh.rs). Back to
    /// its own when full screen ends or the option goes off. Between files it's left as it is,
    /// so a playlist of films doesn't switch back and forth.
    fn match_refresh(&mut self) {
        if !(self.settings.match_refresh && self.host.fullscreen()) {
            self.refresh_for = None;
            if self.desktop_mode.take().is_some() && self.host.fullscreen() {
                self.host.set_fullscreen(true);
                self.check_screen(true);
            }
            return;
        }
        let Some(fps) = self.media.as_ref().and_then(|m| m.frame.as_ref().map(|f| f.rate.unwrap_or(m.info.fps))) else {
            return;
        };
        if self.refresh_for.is_some_and(|f| (f - fps).abs() < 0.001) {
            return;
        }
        self.refresh_for = Some(fps);
        let Some((now, modes)) = self.host.display_modes() else { return };
        let desktop = self.desktop_mode.unwrap_or(now);
        let listed: Vec<refresh::Mode> = modes.iter().map(|(m, _)| *m).collect();
        match refresh::pick(fps, desktop, &listed) {
            Some(want) => {
                self.desktop_mode = Some(desktop);
                if (want.size, want.millihertz) != (now.size, now.millihertz)
                    && let Some((_, handle)) = modes.into_iter().find(|(m, _)| *m == want)
                {
                    log::info!(
                        "refresh rate: {} for {fps:.3} fps (from {})",
                        refresh::describe(want.millihertz),
                        refresh::describe(desktop.millihertz)
                    );
                    self.host.set_exclusive(handle);
                    self.check_screen(true);
                }
            }
            None => {
                if self.desktop_mode.take().is_some() {
                    log::info!("refresh rate: back to {} for {fps:.3} fps", refresh::describe(desktop.millihertz));
                    self.host.set_fullscreen(true);
                    self.check_screen(true);
                }
            }
        }
    }

    /// Puts the display's own mode back, before quitting.
    fn restore_display(&mut self) {
        if self.desktop_mode.take().is_some() && self.host.fullscreen() {
            self.host.set_fullscreen(false);
        }
    }

    /// Tells the engine about changed settings, sizes and comparing.
    fn send_changes(&mut self) {
        self.match_refresh();
        self.check_screen(false);
        let Some(m) = &self.media else { return };
        let mut changed = false;
        if self.sent_screen != Some(self.screen) {
            m.engine.send(Command::Screen(self.screen));
            self.sent_screen = Some(self.screen);
            changed = true;
        }
        let enhance = resolved(&self.settings, &m.path, &m.info);
        if self.sent_enhance.as_ref() != Some(&enhance) {
            m.engine.send(Command::Enhance(enhance.clone()));
            self.sent_enhance = Some(enhance);
            changed = true;
        }
        if self.sent_deint != Some(self.settings.deinterlace) {
            m.engine.send(Command::Deinterlace(self.settings.deinterlace));
            self.sent_deint = Some(self.settings.deinterlace);
            changed = true;
        }
        // A new size is sent once it's settled (a window being dragged bigger goes through
        // dozens, and each rebuilds VSR); till then the last output's scaled to fit.
        let target = self.target;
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
        // The original's made too when comparing, or for a screenshot that needs it.
        let compare =
            self.settings.compare || self.hold.is_some() || self.pending_shot.iter().any(|k| k.needs_original());
        if compare != self.sent_compare {
            m.engine.send(Command::Compare(compare));
            self.sent_compare = compare;
            changed = true;
        }
        if self.sent_crop != Some(self.settings.picture.auto_crop) {
            m.engine.send(Command::AutoCrop(self.settings.picture.auto_crop));
            self.sent_crop = Some(self.settings.picture.auto_crop);
        }
        if self.sent_region != self.region {
            m.engine.send(Command::Region(self.region));
            self.sent_region = self.region;
            changed = true;
        }
        if changed {
            self.refresh();
        }
    }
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
    /// Sharpening, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    sharpen: f32,
    /// Debanding, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    deband: f32,
    /// Skin texture, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    skin: f32,
    /// Denoising (Sharpsight's network), 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    denoise: f32,
    /// Motion deblur, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    motion_deblur: f32,
    /// Steady shaky video, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    steady: f32,
    /// Film grain, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    grain: f32,
    /// Recover detail, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    recover: f32,
    /// Colour upsampled smoothly, not along luma's edges.
    #[arg(long)]
    no_cfl: bool,
    /// RTX HDR on (for SDR video on an HDR display).
    #[arg(long)]
    rtx_hdr: bool,
    /// Frame generation at this quality (low, medium, high), for a display of
    /// SHARPSIGHT_TEST_HZ (60 if unset).
    #[arg(long)]
    frame_gen: Option<String>,
    /// VSR's level: low, medium, high or ultra.
    #[arg(long)]
    level: Option<String>,
    /// RTX Video as the upscaler (Sharpsight's is the default); --level is VSR's.
    #[arg(long)]
    vsr: bool,
    /// Let Auto choose the level and frame generation quality.
    #[arg(long)]
    auto: bool,
    /// Variable refresh: draw each frame when it's due.
    #[arg(long)]
    vrr: bool,
    /// Bitstream Dolby and DTS (muted: silence goes out), where the device takes it.
    #[arg(long)]
    passthrough: bool,
    /// Play the sound too (muted), so the picture follows its clock.
    #[arg(long)]
    audio: bool,
    /// Things to do on the way, as SECS:ACTION, where ACTION is seek=S, pause, play,
    /// audio=TRACK (the menu's, from 0; or audio=none), click=X,Y, hover=X,Y, speed=S,
    /// wheel=X,Y,DOWN (scrolling DOWN points),
    /// press=X,Y and release=X,Y (the mouse button, for drags: hover=X,Y between),
    /// shot=KIND (Enhanced, Original, SideBySide: what act=Screenshot takes),
    /// or act=NAME (what a key does: StepBack, Screenshot, ZoomIn...).
    /// Repeatable.
    #[arg(long = "do")]
    script: Vec<String>,
}

enum Step {
    Click(f32, f32),
    Button(f32, f32, bool),
    Hover(f32, f32),
    /// The wheel turned over a point, by points down.
    Wheel(f32, f32, f32),
    Seek(f64),
    Pause,
    Play,
    Audio(Option<usize>),
    Subs(Option<usize>),
    Subs2(Option<usize>),
    Act(Act),
    Speed(f64),
    Shot(crate::shot::ShotKind),
}

fn parse_step(s: &str) -> Result<(f64, Step)> {
    let (t, a) = anyhow::Context::context(s.split_once(':'), "expected SECS:ACTION")?;
    let (name, arg) = a.split_once('=').unwrap_or((a, ""));
    let step = match name {
        "seek" => Step::Seek(arg.parse()?),
        "click" | "hover" | "press" | "release" => {
            let (x, y) = anyhow::Context::context(arg.split_once(','), "expected X,Y")?;
            let (x, y) = (x.parse()?, y.parse()?);
            match name {
                "click" => Step::Click(x, y),
                "hover" => Step::Hover(x, y),
                _ => Step::Button(x, y, name == "press"),
            }
        }
        "wheel" => {
            let v: Vec<f32> = arg.split(',').map(str::parse).collect::<Result<_, _>>()?;
            anyhow::ensure!(v.len() == 3, "expected X,Y,DOWN");
            Step::Wheel(v[0], v[1], v[2])
        }
        "pause" => Step::Pause,
        "act" => Step::Act(
            *Act::ALL.iter().find(|a| format!("{a:?}") == arg).ok_or_else(|| anyhow::anyhow!("no action {arg}"))?,
        ),
        "speed" => Step::Speed(arg.parse()?),
        "shot" => Step::Shot(
            *crate::shot::ShotKind::ALL
                .iter()
                .find(|k| format!("{k:?}") == arg)
                .ok_or_else(|| anyhow::anyhow!("no screenshot kind {arg}"))?,
        ),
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
    settings.enhance.sharpen = a.sharpen;
    settings.enhance.deband = a.deband;
    settings.enhance.skin = a.skin;
    settings.enhance.denoise = a.denoise;
    settings.enhance.motion_deblur = a.motion_deblur;
    settings.enhance.steady = a.steady;
    settings.enhance.grain = a.grain;
    settings.enhance.upscale.recover = a.recover;
    settings.enhance.chroma_from_luma = !a.no_cfl;
    settings.enhance.auto = a.auto;
    settings.variable_refresh = a.vrr;
    settings.passthrough = a.passthrough;
    if let Some(q) = &a.frame_gen {
        settings.enhance.frame_gen.enabled = true;
        settings.enhance.frame_gen.quality = sharpsight_vfx::FrameGenQuality::parse(q)
            .ok_or_else(|| anyhow::anyhow!("--frame-gen takes low, medium or high"))?;
    }
    if a.vsr {
        settings.enhance.upscale.upscaler = crate::settings::Upscaler::Vsr;
    }
    if let Some(l) = &a.level {
        settings.enhance.upscale.level = crate::bench::parse_mode(&format!("standard-{l}"))
            .ok()
            .and_then(|m| m.level())
            .ok_or_else(|| anyhow::anyhow!("--level takes low, medium, high or ultra"))?;
    }
    let mut ui = Ui::headless(size, settings)?;
    ui.audio_off = !a.audio;
    ui.force_mute = true;
    if let Some(f) = a.wipe {
        ui.wipe = f;
    }
    ui.open_any(&a.file);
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
                Step::Button(x, y, pressed) => {
                    if let Host::Headless { events, .. } = &mut ui.host {
                        let pos = egui::pos2(x, y);
                        events.push(egui::Event::PointerMoved(pos));
                        let button = egui::PointerButton::Primary;
                        events.push(egui::Event::PointerButton { pos, button, pressed, modifiers: Default::default() });
                    }
                }
                Step::Wheel(x, y, down) => {
                    if let Host::Headless { events, .. } = &mut ui.host {
                        events.push(egui::Event::PointerMoved(egui::pos2(x, y)));
                        events.push(egui::Event::MouseWheel {
                            unit: egui::MouseWheelUnit::Point,
                            delta: egui::vec2(0.0, -down),
                            phase: egui::TouchPhase::Move,
                            source: egui::MouseWheelSource::Unknown,
                            modifiers: egui::Modifiers::NONE,
                        });
                    }
                }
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
                Step::Act(a) => ui.act(a),
                Step::Speed(s) => ui.settings.speed = s,
                Step::Shot(k) => ui.settings.shot = k,
            }
            println!("{t:.1}s: done, position was {was:?}");
        }
        let drew = Instant::now();
        ui.redraw()?;
        if a.paused && !paused && started.elapsed().as_secs_f64() > a.after * 0.5 {
            ui.toggle_play();
            paused = true;
        }
        // Drawn about as often as the display it stands for refreshes (less the drawing).
        let frame = 1.0 / ui.host.refresh_hz();
        if let Some(rest) = std::time::Duration::from_secs_f64(frame).checked_sub(drew.elapsed()) {
            std::thread::sleep(rest);
        }
        // Variable refresh: then when the next frame's due.
        let waiting = Instant::now();
        while ui.paced_by_frames() && waiting.elapsed() < Duration::from_millis(200) {
            ui.receive_frames();
            match ui.next_due() {
                Some(due) => {
                    std::thread::sleep(due.saturating_duration_since(Instant::now()));
                    break;
                }
                None => std::thread::sleep(Duration::from_millis(1)),
            }
        }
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
        let st = m.audio.as_ref().and_then(|a| a.output()).map(|o| o.stats());
        if let Some(b) = m.audio.as_ref().and_then(|a| a.bitstreaming()) {
            println!("bitstreaming {b}");
        }
        println!(
            "position {:.3}, audio {pos:?} {st:?}, dropped {} late {}",
            m.player.position(),
            ui.stats.dropped,
            ui.stats.late
        );
        if let Some(p) = ui.stats.summary().pacing {
            println!("shown late: mean {:.2} ms, 95% {:.2} ms", p.mean, p.p95);
        }
    }
    let (w, h, px) = ui.display.capture()?;
    crate::enginetest::save_png(&a.png, w, h, &px)?;
    println!("saved {w}x{h}");
    Ok(())
}

/// The settings as the engine gets them for this video: with the source type the video
/// was given by hand, or for Auto, the one its bitrate suggests.
/// How long frames passed over are counted for, to tell the GPU's not keeping up.
const BEHIND_OVER: Duration = Duration::from_secs(5);

fn resolved(settings: &Settings, path: &Path, info: &VideoInfo) -> Enhance {
    let mut e = settings.enhance.clone();
    if e.upscale.family == Family::Auto {
        e.upscale.family =
            settings.file_source(path).unwrap_or_else(|| Family::guess(&info.codec_name, info.bits_per_pixel).0);
    }
    e.upscale.for_engine();
    e
}

/// Why `resolved` chose the source type it did.
fn source_reason(settings: &Settings, path: &Path, info: &VideoInfo) -> String {
    match settings.file_source(path) {
        Some(_) => "chosen for this video".into(),
        None => Family::guess(&info.codec_name, info.bits_per_pixel).1,
    }
}

/// Whether there's a GPU the engine can play on: NVIDIA's (CUDA), or on a Mac, Metal.
fn gpu_check() -> anyhow::Result<()> {
    #[cfg(target_os = "macos")]
    return sharpsight_metal::Metal::get().map(|_| ());
    #[cfg(not(target_os = "macos"))]
    sharpsight_cuda::Cuda::get().map(|_| ())
}
