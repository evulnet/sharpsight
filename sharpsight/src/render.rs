//! Putting pictures on the screen with wgpu: the window's surface, the video (with the
//! before/after wipe), and the controls drawn by egui on top.

use std::sync::Arc;

use anyhow::{Context, Result};
use winit::window::Window;

use crate::engine::{Encoding, Pixel, Rgba, Store};
use crate::interop::Sharer;

pub struct Display {
    /// None when drawing offscreen.
    pub surface: Option<wgpu::Surface<'static>>,
    /// The picture drawn into when there's no surface.
    offscreen: Option<wgpu::Texture>,
    /// How long the last draw waited for the window's next picture (with vsync, till the
    /// display's next refresh): idle, not work.
    pub waited: std::time::Duration,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    adapter: wgpu::Adapter,
    video: Video,
    subs: Subs,
    pub egui: egui_wgpu::Renderer,
    /// The format the controls and subtitles are drawn in: the window's SDR format.
    ui_format: wgpu::TextureFormat,
    /// The window can be drawn in scRGB (HDR).
    hdr_capable: bool,
    /// Drawing in scRGB, with SDR white at this many nits.
    hdr: Option<f32>,
    /// SDR white when drawing HDR, nits: switched to when HDR pictures come.
    pub hdr_white: f32,
    /// Always drawing HDR (SHARPSIGHT_TEST_HDR).
    hdr_forced: bool,
    /// In HDR, the controls and subtitles are drawn here, then put over the video.
    overlay: Option<wgpu::Texture>,
    composite: Composite,
    /// Makes memory the engine can put frames in for this device, if it can be shared.
    pub sharer: Option<Arc<Sharer>>,
}

/// Pixel rectangle on the surface.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    /// The largest rectangle of `aspect` (width / height) centred in `area`, on whole pixels.
    pub fn fit(area: Rect, aspect: f32) -> Rect {
        if area.w <= 0.0 || area.h <= 0.0 || aspect <= 0.0 {
            return Rect::default();
        }
        let (w, h) = if area.w / area.h > aspect { (area.h * aspect, area.h) } else { (area.w, area.w / aspect) };
        let (w, h) = (w.round().max(1.0), h.round().max(1.0));
        Rect { x: (area.x + (area.w - w) / 2.0).round(), y: (area.y + (area.h - h) / 2.0).round(), w, h }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewUniform {
    rect: [f32; 4],
    wipe: [f32; 4],
    flags: [u32; 4],
    decode: [f32; 4],
    /// The original's, when comparing (x and y as in `decode`).
    source_decode: [f32; 4],
    /// The part of the picture shown (cropped): left, top, width, height, as fractions.
    crop: [f32; 4],
    /// x: quarter turns clockwise to show it upright.
    turn: [u32; 4],
}

struct Video {
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    enhanced: Option<wgpu::Texture>,
    source: Option<wgpu::Texture>,
    bind: Option<wgpu::BindGroup>,
    /// A 1x1 black texture standing in for a missing source.
    blank: wgpu::Texture,
    /// Shrinking first: the enhanced picture shrunk to the size it's shown (its own way
    /// up, cropped), so it's sharpened 1:1, with neighbours a pixel apart in the picture
    /// as shown rather than taps of the unshrunk one (which let its finer detail, and
    /// compression blocks, back in). The pipeline drawing it (for its format), the
    /// picture, and the uniform and bind group the second pass reads it with.
    shrink_pipeline: Option<(wgpu::TextureFormat, wgpu::RenderPipeline)>,
    shrunk: Option<wgpu::Texture>,
    shrunk_uniform: wgpu::Buffer,
    shrunk_bind: Option<wgpu::BindGroup>,
    /// Counts draws, to vary the dither.
    frame: u32,
    /// What the pictures' values mean.
    encoding: Encoding,
    source_encoding: Encoding,
}

/// What to draw this frame.
pub struct Frame<'a> {
    pub rect: Rect,
    /// The part of the picture in `rect`: left, top, width and height, as fractions of it.
    pub crop: [f32; 4],
    /// Quarter turns clockwise to show the picture upright (the crop's the picture's way up).
    pub turns: u32,
    /// The wipe line's x, in pixels, if comparing.
    pub wipe: Option<f32>,
    /// Sharpening for the enhanced picture, 0 (none) to 1.
    pub sharpen: f32,
    /// Film grain on the enhanced picture, 0 (none) to 1, and a number for the video frame
    /// shown (the grain changes when it does).
    pub grain: f32,
    pub grain_seed: u32,
    pub egui: &'a [egui::ClippedPrimitive],
    pub egui_textures: &'a egui::TexturesDelta,
    pub pixels_per_point: f32,
}

impl Display {
    /// Draws into `window`, or with none, into an offscreen picture of `size`.
    pub fn new(window: Option<Arc<Window>>, size: (u32, u32)) -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let surface = match &window {
            Some(w) => Some(instance.create_surface(w.clone()).context("creating the window's surface")?),
            None => None,
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .context("no graphics adapter can draw to this window")?;
        let info = adapter.get_info();
        log::info!("display on {} ({:?})", info.name, info.backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("sharpsight"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .context("opening the graphics device")?;
        let (format, alpha_mode, (width, height)) = match (&surface, &window) {
            (Some(surface), Some(window)) => {
                let caps = surface.get_capabilities(&adapter);
                // A plain (non-sRGB) format: the video's values are already gamma-encoded and
                // go out untouched. 10 bits where the display takes it (deep video's
                // gradients are dithered to whatever it is), else 8.
                let ten = std::env::var_os("SHARPSIGHT_8BIT_SURFACE").is_none()
                    && caps.formats.contains(&wgpu::TextureFormat::Rgb10a2Unorm);
                let format = if ten { Some(wgpu::TextureFormat::Rgb10a2Unorm) } else { None }
                    .or_else(|| {
                        caps.formats
                            .iter()
                            .copied()
                            .find(|f| matches!(f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
                    })
                    .or_else(|| caps.formats.first().map(|f| f.remove_srgb_suffix()))
                    .context("the window's surface offers no formats")?;
                log::info!("drawing to the window in {format:?}");
                let size = window.inner_size();
                let alpha = caps.alpha_modes.first().copied().unwrap_or(wgpu::CompositeAlphaMode::Auto);
                (format, alpha, (size.width, size.height))
            }
            // SHARPSIGHT_TEST_HDR draws offscreen as an HDR window would be drawn.
            _ if std::env::var_os("SHARPSIGHT_TEST_HDR").is_some() => {
                (wgpu::TextureFormat::Rgba8Unorm, wgpu::CompositeAlphaMode::Auto, size)
            }
            // SHARPSIGHT_TEST_10BIT draws offscreen as a 10-bit window would be drawn.
            _ if std::env::var_os("SHARPSIGHT_TEST_10BIT").is_some() => {
                (wgpu::TextureFormat::Rgb10a2Unorm, wgpu::CompositeAlphaMode::Auto, size)
            }
            _ => (wgpu::TextureFormat::Rgba8Unorm, wgpu::CompositeAlphaMode::Auto, size),
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Srgb,
            width: width.max(1),
            height: height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        if let Some(s) = &surface {
            s.configure(&device, &config);
        }
        let hdr_capable = match &surface {
            Some(s) => s.get_capabilities(&adapter).format_capabilities.iter().any(|c| {
                c.format == wgpu::TextureFormat::Rgba16Float
                    && c.color_spaces.contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR)
            }),
            None => std::env::var_os("SHARPSIGHT_TEST_HDR").is_some(),
        };
        let video = Video::new(&device, format);
        let subs = Subs::new(&device, format);
        let egui = egui_wgpu::Renderer::new(&device, format, egui_wgpu::RendererOptions::default());
        let composite = Composite::new(&device);
        let sharer = match Sharer::new(&device) {
            Ok(s) => {
                log::info!("frames go to the display without leaving the GPU");
                Some(s)
            }
            Err(e) => {
                log::info!("frames go to the display through system memory ({e:#})");
                None
            }
        };
        let mut display = Self {
            sharer,
            surface,
            offscreen: None,
            waited: std::time::Duration::ZERO,
            device,
            queue,
            config,
            adapter,
            video,
            subs,
            egui,
            ui_format: format,
            hdr_capable,
            hdr: None,
            hdr_white: 203.0,
            hdr_forced: false,
            overlay: None,
            composite,
        };
        if display.surface.is_none() {
            let white = std::env::var("SHARPSIGHT_TEST_HDR").ok().and_then(|v| v.parse().ok());
            display.hdr_forced = display.set_hdr(white).is_some();
            display.offscreen = Some(offscreen_texture(&display.device, &display.config));
        }
        Ok(display)
    }

    /// The window's display's HDR state, as the system reports it (None: unknown).
    pub fn display_hdr(&self) -> Option<wgpu::DisplayHdrInfo> {
        let s = self.surface.as_ref()?;
        Some(s.display_hdr_info(&self.adapter))
    }

    /// The window can be drawn in HDR (scRGB).
    pub fn hdr_capable(&self) -> bool {
        self.hdr_capable
    }

    /// Draws in scRGB, with SDR white (the controls, subtitles and SDR video) at `white`
    /// nits; or None, in SDR. Returns the SDR white in effect, if HDR is on.
    pub fn set_hdr(&mut self, white: Option<f32>) -> Option<f32> {
        let want = white.filter(|_| self.hdr_capable);
        if want.is_some() == self.hdr.is_some() {
            self.hdr = want;
            return want;
        }
        let (format, space) = match want {
            Some(_) => (wgpu::TextureFormat::Rgba16Float, wgpu::SurfaceColorSpace::ExtendedSrgbLinear),
            None => (self.ui_format, wgpu::SurfaceColorSpace::Srgb),
        };
        log::info!("drawing in {format:?} {space:?}");
        (self.config.format, self.config.color_space) = (format, space);
        match &self.surface {
            Some(s) => s.configure(&self.device, &self.config),
            None => self.offscreen = Some(offscreen_texture(&self.device, &self.config)),
        }
        self.video.set_format(&self.device, format);
        self.overlay = None;
        self.hdr = want;
        want
    }

    pub fn hdr(&self) -> Option<f32> {
        self.hdr
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        crate::watch::window(crate::watch::Step::Resizing);
        if (w, h) != (self.config.width, self.config.height) && w > 0 && h > 0 {
            (self.config.width, self.config.height) = (w, h);
            self.overlay = None;
            match &self.surface {
                Some(s) => s.configure(&self.device, &self.config),
                None => self.offscreen = Some(offscreen_texture(&self.device, &self.config)),
            }
        }
    }

    /// Bits a channel the window shows.
    pub fn surface_bits(&self) -> u32 {
        surface_bits(self.config.format)
    }

    pub fn max_texture_side(&self) -> usize {
        self.device.limits().max_texture_dimension_2d as usize
    }

    /// Uploads a frame: the enhanced picture and, when comparing, the original.
    /// Takes the frame to show (and the original, when comparing). True if they're being
    /// copied from shared memory, which mustn't be reused till [`after_gpu`](Self::after_gpu)
    /// says.
    pub fn upload(&mut self, enhanced: &Rgba, source: Option<&Rgba>) -> bool {
        crate::watch::window(crate::watch::Step::Uploading);
        // HDR pictures switch the window to HDR, and SDR ones back.
        let hdr = matches!(enhanced.encoding, Encoding::ScRgb | Encoding::Pq);
        if self.hdr_forced {
            self.hdr = Some(self.hdr_white);
        } else if hdr != self.hdr.is_some() || self.hdr.is_some_and(|w| w != self.hdr_white) {
            if self.set_hdr(hdr.then_some(self.hdr_white)).is_none() && hdr {
                log::warn!("HDR pictures, but the window can't be drawn in HDR");
            }
        }
        let v = &mut self.video;
        v.encoding = enhanced.encoding;
        v.source_encoding = source.map_or(enhanced.encoding, |s| s.encoding);
        let mut enc = None;
        let changed_a = upload(&self.device, &self.queue, &mut v.enhanced, enhanced, &mut enc);
        let changed_b = match source {
            Some(s) => upload(&self.device, &self.queue, &mut v.source, s, &mut enc),
            None => v.source.take().is_some(),
        };
        if changed_a || changed_b {
            v.bind = None;
            v.shrunk_bind = None;
        }
        let Some(enc) = enc else { return false };
        self.queue.submit([enc.finish()]);
        true
    }

    /// Calls `f` once the GPU's done with what's been given it so far (as soon as
    /// [`poll`](Self::poll) or drawing finds it so).
    pub fn after_gpu(&self, f: impl FnOnce() + Send + 'static) {
        self.queue.on_submitted_work_done(f);
    }

    /// Runs the [`after_gpu`](Self::after_gpu) calls that are due.
    pub fn poll(&self) {
        crate::watch::window(crate::watch::Step::Polling);
        let _ = self.device.poll(wgpu::PollType::Poll);
    }

    /// The subtitles to draw over the video from now on (none: an empty list), drawn for
    /// the surface's size.
    pub fn set_subtitles(&mut self, bitmaps: &[sharpsight_subs::Bitmap]) {
        self.subs.set(&self.device, &self.queue, bitmaps);
    }

    pub fn has_video(&self) -> bool {
        self.video.enhanced.is_some()
    }

    pub fn clear_video(&mut self) {
        self.video.enhanced = None;
        self.video.source = None;
        self.video.bind = None;
        self.video.shrunk_bind = None;
    }

    /// Size of the picture last uploaded.
    pub fn video_size(&self) -> Option<(u32, u32)> {
        self.video.enhanced.as_ref().map(|t| (t.width(), t.height()))
    }

    pub fn draw(&mut self, frame: &Frame) -> Result<()> {
        // egui's textures change even when nothing's drawn (the window not shown yet, say):
        // a frame's changes are made whatever, or a later one updates a texture never made.
        for (id, deltas) in &frame.egui_textures.set {
            for delta in deltas {
                self.egui.update_texture(&self.device, &self.queue, *id, delta);
            }
        }
        crate::watch::window(crate::watch::Step::Acquiring);
        let acquiring = std::time::Instant::now();
        self.waited = std::time::Duration::ZERO;
        let texture = match &self.surface {
            None => None,
            Some(surface) => Some(match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                    self.free_textures(frame);
                    return Ok(());
                }
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    surface.configure(&self.device, &self.config);
                    self.free_textures(frame);
                    return Ok(());
                }
                other => {
                    self.free_textures(frame);
                    anyhow::bail!("the window's surface failed: {other:?}")
                }
            }),
        };
        self.waited = acquiring.elapsed();
        crate::watch::window(crate::watch::Step::Drawing);
        let target = match (&texture, &self.offscreen) {
            (Some(t), _) => t.texture.create_view(&wgpu::TextureViewDescriptor::default()),
            (None, Some(t)) => t.create_view(&wgpu::TextureViewDescriptor::default()),
            (None, None) => anyhow::bail!("nothing to draw into"),
        };
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.config.width, self.config.height],
            pixels_per_point: frame.pixels_per_point,
        };
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        let extra = self.egui.update_buffers(&self.device, &self.queue, &mut encoder, frame.egui, &screen);

        let v = &mut self.video;
        let uniform = ViewUniform {
            rect: [frame.rect.x, frame.rect.y, frame.rect.w, frame.rect.h],
            wipe: [
                frame.wipe.filter(|_| v.source.is_some()).unwrap_or(-1.0),
                2.0,
                // Deep pictures are dithered to the surface's steps.
                if self.hdr.is_none()
                    && v.enhanced.as_ref().is_some_and(|t| t.format() == wgpu::TextureFormat::Rgba16Float)
                {
                    ((1u32 << surface_bits(self.config.format)) - 1) as f32
                } else {
                    0.0
                },
                frame.sharpen.clamp(0.0, 1.0),
            ],
            flags: {
                // Drawn 1:1 when the picture, cropped, is exactly the rectangle's size.
                let c = frame.crop;
                let shown =
                    if frame.turns % 2 == 1 { (frame.rect.h, frame.rect.w) } else { (frame.rect.w, frame.rect.h) };
                let one = v.enhanced.as_ref().filter(|t| {
                    let (w, h) = (t.width() as f32, t.height() as f32);
                    ((w * c[2]).round(), (h * c[3]).round()) == shown
                });
                let offset = one.map_or((0, 0), |t| {
                    ((t.width() as f32 * c[0]).round() as u32, (t.height() as f32 * c[1]).round() as u32)
                });
                v.frame = v.frame.wrapping_add(1);
                [one.is_some() as u32, v.frame, offset.0, offset.1]
            },
            decode: decode(self.hdr, v.encoding),
            source_decode: decode(self.hdr, v.source_encoding),
            crop: frame.crop,
            turn: [frame.turns % 4, frame.grain_seed, frame.grain.clamp(0.0, 1.0).to_bits(), 0],
        };
        self.queue.write_buffer(&v.uniform, 0, bytemuck::bytes_of(&uniform));
        if v.bind.is_none() && v.enhanced.is_some() {
            v.bind = Some(v.bind_group(&self.device));
        }
        // Shrunk and sharpened: shrunk first, into a picture the size it's shown.
        let shown = if frame.turns % 2 == 1 { (frame.rect.h, frame.rect.w) } else { (frame.rect.w, frame.rect.h) };
        let most = self.device.limits().max_texture_dimension_2d as f32;
        let shrink_first = v.enhanced.as_ref().filter(|t| {
            let (w, h) = (t.width() as f32 * frame.crop[2], t.height() as f32 * frame.crop[3]);
            uniform.flags[0] == 0
                && uniform.wipe[3] > 0.0
                && (w > shown.0 * 1.01 || h > shown.1 * 1.01)
                && shown.0 >= 1.0
                && shown.1 >= 1.0
                && shown.0 <= most
                && shown.1 <= most
                && std::env::var_os("SHARPSIGHT_NO_SHRINK_PASS").is_none()
        });
        let draw_bind = match shrink_first {
            Some(t) => {
                let (w, h, format) = (shown.0.round() as u32, shown.1.round() as u32, t.format());
                if v.shrunk.as_ref().is_none_or(|s| (s.width(), s.height(), s.format()) != (w, h, format)) {
                    v.shrunk = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                        label: Some("shrunk"),
                        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    }));
                    v.shrunk_bind = None;
                }
                if v.shrink_pipeline.as_ref().is_none_or(|(f, _)| *f != format) {
                    let p = video_pipeline(&self.device, &v.shader, &v.pipeline_layout, format, "fs_shrink");
                    v.shrink_pipeline = Some((format, p));
                }
                let shrunk = v.shrunk.as_ref().expect("just made");
                if v.shrunk_bind.is_none() {
                    v.shrunk_bind = Some(v.bind_group_with(&self.device, shrunk, &v.shrunk_uniform));
                }
                // Then drawn 1:1 from it.
                let mut one = uniform;
                one.flags = [1, uniform.flags[1], 0, 0];
                self.queue.write_buffer(&v.shrunk_uniform, 0, bytemuck::bytes_of(&one));
                let view = shrunk.create_view(&wgpu::TextureViewDescriptor::default());
                let mut pass = begin(&mut encoder, &view, "shrink", wgpu::LoadOp::Clear(wgpu::Color::BLACK));
                pass.set_pipeline(&v.shrink_pipeline.as_ref().expect("just made").1);
                pass.set_bind_group(0, v.bind.as_ref().expect("made with the picture"), &[]);
                pass.draw(0..3, 0..1);
                drop(pass);
                v.shrunk_bind.as_ref()
            }
            None => v.bind.as_ref(),
        };
        let size = (self.config.width, self.config.height);
        {
            let mut pass = begin(&mut encoder, &target, "video", wgpu::LoadOp::Clear(wgpu::Color::BLACK));
            if let Some(bind) = draw_bind {
                pass.set_pipeline(&v.pipeline);
                pass.set_bind_group(0, bind, &[]);
                pass.draw(0..3, 0..1);
            }
            if self.hdr.is_none() {
                self.subs.draw(&mut pass, &self.queue, size);
                self.egui.render(&mut pass, frame.egui, &screen);
            }
        }
        if let Some(white) = self.hdr {
            // The controls and subtitles, drawn in SDR, then put over the video at SDR white.
            if self.overlay.as_ref().is_none_or(|t| (t.width(), t.height()) != size) {
                self.overlay = Some(self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("overlay"),
                    size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: self.ui_format,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                }));
                self.composite.bind = None;
            }
            let overlay = self.overlay.as_ref().expect("just made");
            let view = overlay.create_view(&wgpu::TextureViewDescriptor::default());
            {
                let mut pass = begin(&mut encoder, &view, "overlay", wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT));
                self.subs.draw(&mut pass, &self.queue, size);
                self.egui.render(&mut pass, frame.egui, &screen);
            }
            let mut pass = begin(&mut encoder, &target, "composite", wgpu::LoadOp::Load);
            self.composite.draw(&self.device, &self.queue, &mut pass, &view, white / 80.0);
        }
        self.queue.submit(extra.into_iter().chain([encoder.finish()]));
        if let Some(t) = texture {
            crate::watch::window(crate::watch::Step::Presenting);
            self.queue.present(t);
        }
        crate::watch::window(crate::watch::Step::Drawing);
        self.free_textures(frame);
        Ok(())
    }

    /// The textures egui's done with, after the frame.
    fn free_textures(&mut self, frame: &Frame) {
        for id in &frame.egui_textures.free {
            self.egui.free_texture(id);
        }
    }
}

/// A render pass onto `view`.
fn begin(
    encoder: &mut wgpu::CommandEncoder,
    view: &wgpu::TextureView,
    label: &str,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'static> {
    encoder
        .begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
            })],
            ..Default::default()
        })
        .forget_lifetime()
}

/// Puts the SDR overlay (controls and subtitles) over HDR video: its sRGB values to linear
/// light at SDR white.
struct Composite {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    bind: Option<wgpu::BindGroup>,
}

impl Composite {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("composite"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("composite"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("composite"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("composite"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("composite"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, layout, uniform, bind: None }
    }

    fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'static>,
        overlay: &wgpu::TextureView,
        scale: f32,
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&[scale, 0.0, 0.0, 0.0]));
        let bind = self.bind.get_or_insert_with(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("composite"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(overlay) },
                ],
            })
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &*bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn surface_bits(f: wgpu::TextureFormat) -> u32 {
    match f {
        wgpu::TextureFormat::Rgb10a2Unorm => 10,
        _ => 8,
    }
}

fn offscreen_texture(device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("offscreen"),
        size: wgpu::Extent3d { width: config.width, height: config.height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl Display {
    /// The offscreen picture's pixels (RGBA, tightly packed), after drawing.
    /// The picture on screen (or with `original`, the original beside it when comparing), as
    /// it's held: its size, format, what its values mean, and its pixels (rows unpadded).
    pub fn picture(&self, original: bool) -> Option<Result<Picture>> {
        let v = &self.video;
        let (tex, encoding) =
            if original { (v.source.as_ref()?, v.source_encoding) } else { (v.enhanced.as_ref()?, v.encoding) };
        Some(self.read(tex).map(|(pitch, data)| {
            let bpp = if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 };
            let row = tex.width() as usize * bpp;
            let mut px = Vec::with_capacity(row * tex.height() as usize);
            for r in data.chunks(pitch).take(tex.height() as usize) {
                px.extend_from_slice(&r[..row]);
            }
            Picture { width: tex.width(), height: tex.height(), format: tex.format(), encoding, pixels: px }
        }))
    }

    /// A texture's pixels, in rows `pitch` bytes apart.
    fn read(&self, tex: &wgpu::Texture) -> Result<(usize, Vec<u8>)> {
        let (w, h) = (tex.width(), tex.height());
        let bpp = if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 };
        let pitch = (w as usize * bpp).next_multiple_of(256);
        // A mistake here fails the screenshot, not the player.
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("read"),
            size: (pitch * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read") });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let cmds = enc.finish();
        if let Some(e) = pollster::block_on(scope.pop()) {
            anyhow::bail!("couldn't read the picture back: {e}");
        }
        self.queue.submit([cmds]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let data = slice.get_mapped_range()?.to_vec();
        Ok((pitch, data))
    }

    pub fn capture(&self) -> Result<(u32, u32, Vec<u8>)> {
        let Some(tex) = &self.offscreen else { anyhow::bail!("not drawing offscreen") };
        let (w, h) = (tex.width(), tex.height());
        let bpp = if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 4 };
        let pitch = (w as usize * bpp).next_multiple_of(256);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("capture"),
            size: (pitch * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("capture") });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let data = slice.get_mapped_range()?;
        let mut px = Vec::with_capacity(w as usize * 4 * h as usize);
        for row in data.chunks(pitch).take(h as usize) {
            if tex.format() == wgpu::TextureFormat::Rgba16Float {
                // scRGB, shown as SDR (SDR white as white, brighter clipped) to look at.
                let white = self.hdr.unwrap_or(80.0) / 80.0;
                for p in row[..w as usize * 8].chunks_exact(8) {
                    let c = |i: usize| {
                        let v = half_to_f32(u16::from_le_bytes([p[i * 2], p[i * 2 + 1]])) / white;
                        let v = v.clamp(0.0, 1.0);
                        let e = if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
                        (e * 255.0).round() as u8
                    };
                    px.extend_from_slice(&[c(0), c(1), c(2), 255]);
                }
                continue;
            }
            let row = &row[..w as usize * 4];
            if tex.format() == wgpu::TextureFormat::Rgb10a2Unorm {
                for p in row.chunks_exact(4) {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let c = |shift: u32| (((v >> shift) & 1023) as f32 * 255.0 / 1023.0).round() as u8;
                    px.extend_from_slice(&[c(0), c(10), c(20), 255]);
                }
            } else {
                px.extend_from_slice(row);
            }
        }
        Ok((w, h, px))
    }
}

/// A picture read back from the display.
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub encoding: Encoding,
    pub pixels: Vec<u8>,
}

/// An IEEE half float's value.
pub(crate) fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as f32;
    sign * match exp {
        0 => frac * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + frac / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// Copies `pic` into `slot`'s texture (made anew if the size changed); true if it was.
/// The shader's `decode` for pictures encoded as `e`, drawing in HDR at `hdr` SDR white.
fn decode(hdr: Option<f32>, e: Encoding) -> [f32; 4] {
    match hdr {
        None => [0.0, 1.0, 0.0, 1.0],
        Some(white) => {
            let sdr = white / 80.0;
            match e {
                Encoding::Gamma => [1.0, sdr, 1.0, sdr],
                Encoding::Srgb => [2.0, sdr, 1.0, sdr],
                Encoding::ScRgb => [0.0, 1.0, 1.0, sdr],
                Encoding::Pq => [3.0, 10000.0 / 80.0, 1.0, sdr],
            }
        }
    }
}

/// Puts `pic` in the texture `slot` (made anew if it doesn't fit, returning true): from
/// system memory at once, or from shared memory by a copy added to `enc`.
fn upload(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    slot: &mut Option<wgpu::Texture>,
    pic: &Rgba,
    enc: &mut Option<wgpu::CommandEncoder>,
) -> bool {
    let mut made = false;
    let format = match pic.pixel {
        Pixel::Rgba8 => wgpu::TextureFormat::Rgba8Unorm,
        Pixel::Rgb10a2 => wgpu::TextureFormat::Rgb10a2Unorm,
        Pixel::RgbaF16 => wgpu::TextureFormat::Rgba16Float,
    };
    if slot.as_ref().is_none_or(|t| (t.width(), t.height(), t.format()) != (pic.width, pic.height, format)) {
        *slot = Some(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("video"),
            size: wgpu::Extent3d { width: pic.width, height: pic.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            // COPY_SRC: read back for screenshots.
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        }));
        made = true;
    }
    let texture = slot.as_ref().expect("just made");
    let len = pic.pitch * pic.height as usize;
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pic.pitch as u32), rows_per_image: None };
    let size = wgpu::Extent3d { width: pic.width, height: pic.height, depth_or_array_layers: 1 };
    match &pic.pixels {
        Store::Host(b) => queue.write_texture(texture.as_image_copy(), &b.bytes()[..len], layout, size),
        #[cfg(target_os = "macos")]
        Store::Metal(b) => queue.write_texture(texture.as_image_copy(), &b.bytes()[..len], layout, size),
        Store::Shared(b) => enc
            .get_or_insert_with(|| {
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") })
            })
            .copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo { buffer: &b.buffer, layout },
                texture.as_image_copy(),
                size,
            ),
    }
    made
}

/// The subtitles: their bitmaps packed into one texture, and a quad for each.
struct Subs {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    atlas: Option<wgpu::Texture>,
    pieces: Option<wgpu::Buffer>,
    count: u32,
    bind: Option<wgpu::BindGroup>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Piece {
    dst: [f32; 4],
    src: [f32; 2],
}

/// How wide the atlas's rows get before another's started.
const ATLAS_ROW: u32 = 4096;

impl Subs {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("subtitles"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/subs.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("subtitles"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("subtitles"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("subtitles"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Piece>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x2],
                })],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("subtitles screen"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { pipeline, layout, uniform, atlas: None, pieces: None, count: 0, bind: None }
    }

    fn set(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, bitmaps: &[sharpsight_subs::Bitmap]) {
        let bitmaps: Vec<_> = bitmaps.iter().filter(|b| b.w > 0 && b.h > 0).collect();
        self.count = 0;
        if bitmaps.is_empty() {
            return;
        }
        // Rows, left to right.
        let (mut x, mut y, mut row_h, mut width) = (0u32, 0u32, 0u32, 0u32);
        let mut at = Vec::with_capacity(bitmaps.len());
        for b in &bitmaps {
            if x > 0 && x + b.w > ATLAS_ROW {
                (x, y, row_h) = (0, y + row_h, 0);
            }
            at.push((x, y));
            x += b.w;
            width = width.max(x);
            row_h = row_h.max(b.h);
        }
        let height = y + row_h;
        let max = device.limits().max_texture_dimension_2d;
        if width > max || height > max {
            log::warn!("subtitles of {width}x{height} pixels are too big to draw");
            return;
        }
        if self.atlas.as_ref().is_none_or(|t| t.width() < width || t.height() < height) {
            let size = wgpu::Extent3d {
                width: width.next_power_of_two().min(max),
                height: height.next_power_of_two().min(max),
                depth_or_array_layers: 1,
            };
            self.atlas = Some(device.create_texture(&wgpu::TextureDescriptor {
                label: Some("subtitles"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            }));
            self.bind = None;
        }
        let atlas = self.atlas.as_ref().expect("just made");
        let mut pieces = Vec::with_capacity(bitmaps.len());
        for (b, &(ax, ay)) in bitmaps.iter().zip(&at) {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: atlas,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: ax, y: ay, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &b.rgba,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(b.w * 4), rows_per_image: None },
                wgpu::Extent3d { width: b.w, height: b.h, depth_or_array_layers: 1 },
            );
            pieces.push(Piece { dst: [b.x as f32, b.y as f32, b.w as f32, b.h as f32], src: [ax as f32, ay as f32] });
        }
        let bytes: &[u8] = bytemuck::cast_slice(&pieces);
        if self.pieces.as_ref().is_none_or(|p| p.size() < bytes.len() as u64) {
            self.pieces = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("subtitle pieces"),
                size: (bytes.len() as u64).next_power_of_two(),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        queue.write_buffer(self.pieces.as_ref().expect("just made"), 0, bytes);
        if self.bind.is_none() {
            let view = atlas.create_view(&wgpu::TextureViewDescriptor::default());
            self.bind = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("subtitles"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                ],
            }));
        }
        self.count = pieces.len() as u32;
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'static>, queue: &wgpu::Queue, size: (u32, u32)) {
        let (Some(bind), Some(pieces)) = (&self.bind, &self.pieces) else { return };
        if self.count == 0 {
            return;
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&[size.0 as f32, size.1 as f32, 0.0, 0.0]));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.set_vertex_buffer(0, pieces.slice(..));
        pass.draw(0..6, 0..self.count);
    }
}

fn video_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    entry: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("video"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Video {
    fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("video"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/video.wgsl").into()),
        });
        let texture_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("video"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                texture_entry(1),
                texture_entry(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("video"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = video_pipeline(device, &shader, &pipeline_layout, format, "fs");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("video"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("video view"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shrunk_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("video view, shrunk"),
            size: std::mem::size_of::<ViewUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let blank = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("blank"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            shader,
            pipeline_layout,
            pipeline,
            layout,
            sampler,
            uniform,
            enhanced: None,
            source: None,
            bind: None,
            blank,
            shrink_pipeline: None,
            shrunk: None,
            shrunk_uniform,
            shrunk_bind: None,
            frame: 0,
            encoding: Encoding::Gamma,
            source_encoding: Encoding::Gamma,
        }
    }

    /// Draws into `format` from now on.
    fn set_format(&mut self, device: &wgpu::Device, format: wgpu::TextureFormat) {
        self.pipeline = video_pipeline(device, &self.shader, &self.pipeline_layout, format, "fs");
    }

    fn bind_group(&self, device: &wgpu::Device) -> wgpu::BindGroup {
        self.bind_group_with(device, self.enhanced.as_ref().unwrap_or(&self.blank), &self.uniform)
    }

    /// Reading `enhanced` (the picture, or it shrunk) with `uniform`, and the original.
    fn bind_group_with(
        &self,
        device: &wgpu::Device,
        enhanced: &wgpu::Texture,
        uniform: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let enhanced = view(enhanced);
        let source = view(self.source.as_ref().unwrap_or(&self.blank));
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("video"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&enhanced) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&source) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_letterboxed_and_pillarboxed() {
        let area = Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1200.0 };
        assert_eq!(Rect::fit(area, 16.0 / 9.0), Rect { x: 0.0, y: 60.0, w: 1920.0, h: 1080.0 });
        let r = Rect::fit(area, 4.0 / 3.0);
        assert_eq!((r.w, r.h, r.x), (1600.0, 1200.0, 160.0));
    }

    /// The display's GPU time a frame, drawing a supersampled portrait 1080p picture
    /// (2160x3840) full screen on 4K (1215x2160) and in a window (751x1335), sharpened,
    /// with the shrink pass and without (SHARPSIGHT_NO_SHRINK_PASS). Needs a GPU:
    /// `cargo test --release -p sharpsight shrink_pass_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn shrink_pass_cost() {
        let mut d = Display::new(None, (3840, 2160)).unwrap();
        let (w, h) = (2160u32, 3840u32);
        let tex = d.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("test picture"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut seed = 1u32;
        let px: Vec<u8> = (0..w * h * 4)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed >> 24) as u8
            })
            .collect();
        d.queue.write_texture(
            tex.as_image_copy(),
            &px,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        d.video.enhanced = Some(tex);
        d.video.bind = None;
        d.video.shrunk_bind = None;
        let deltas = egui::TexturesDelta::default();
        for (name, rect) in [
            ("full screen 1215x2160", Rect { x: 1312.0, y: 0.0, w: 1215.0, h: 2160.0 }),
            ("window 751x1335", Rect { x: 0.0, y: 0.0, w: 751.0, h: 1335.0 }),
        ] {
            for off in [false, true] {
                // SAFETY: this test alone reads it, on this thread.
                unsafe {
                    if off {
                        std::env::set_var("SHARPSIGHT_NO_SHRINK_PASS", "1");
                    } else {
                        std::env::remove_var("SHARPSIGHT_NO_SHRINK_PASS");
                    }
                }
                let frame = Frame {
                    rect,
                    crop: [0.0, 0.0, 1.0, 1.0],
                    turns: 0,
                    wipe: None,
                    sharpen: 0.75,
                    grain: 0.0,
                    grain_seed: 0,
                    egui: &[],
                    egui_textures: &deltas,
                    pixels_per_point: 1.0,
                };
                let mut times = Vec::new();
                for i in 0..120 {
                    d.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    let t = std::time::Instant::now();
                    d.draw(&frame).unwrap();
                    d.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if i >= 20 {
                        times.push(t.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                times.sort_by(f64::total_cmp);
                let pass = if off { "one pass (before)" } else { "shrink pass (now)" };
                println!("{name}, {pass}: median {:.3} ms, 90% {:.3} ms", times[50], times[90]);
            }
        }
    }
}
