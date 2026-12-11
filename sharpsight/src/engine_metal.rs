//! The engine's GPU work on macOS, on Metal (`sharpsight-metal`): the decoded picture's
//! planes into Metal's memory, converted to RGBA as on NVIDIA (the same kernel, ported, and
//! the same colour maths), and handed to the display. The enhancements are being ported;
//! until they are, this shows the video as it is.

use anyhow::{Result, bail};
use sharpsight_metal::upscale::{Picture, Step, UpscaleBuffers, UpscaleNet, Upscaler};
use sharpsight_metal::{Buffer, Metal, Pipeline, Use};

use super::*;

/// Metal's things, kept from frame to frame.
pub struct State {
    metal: &'static Metal,
    proxy_k: Pipeline,
    rgba8: Pipeline,
    rgb10a2: Pipeline,
    rgbaf16: Pipeline,
    /// The decoded planes, copied in, rows packed.
    planes: Vec<Buffer>,
    /// For chroma from luma: the luma under each chroma sample.
    proxy: Option<Buffer>,
    /// Frames converted, to vary the dither.
    frame: u32,
    /// Sharpsight's upscaler's memory, for the size it last ran at; the time of the frame
    /// it last ran on; and why it's off, if it couldn't run (or keep up).
    ours: Option<UpscaleBuffers>,
    ours_last: Option<f64>,
    ours_failed: Option<String>,
    /// The converted picture, while it's upscaled (the slot's buffer is the upscale's).
    converted: Option<Buffer>,
    /// Frames in a row the upscaler took longer than a frame has.
    slow: u32,
}

impl State {
    fn new() -> Result<Self> {
        let metal = Metal::get()?;
        Ok(Self {
            metal,
            proxy_k: metal.pipeline("luma_proxy")?,
            rgba8: metal.pipeline("yuv_to_rgba8")?,
            rgb10a2: metal.pipeline("yuv_to_rgb10a2")?,
            rgbaf16: metal.pipeline("yuv_to_rgbaf16")?,
            planes: Vec::new(),
            proxy: None,
            frame: 0,
            ours: None,
            ours_last: None,
            ours_failed: None,
            converted: None,
            slow: 0,
        })
    }

    /// Copies `pic`'s planes in (packed rows): their addresses and pitches.
    fn upload(&mut self, l: &Layout, ptrs: &[*const u8], pitches: &[usize]) -> Result<(Vec<u64>, Vec<usize>)> {
        let sizes = l.plane_sizes();
        if self.planes.len() != sizes.len() || self.planes.iter().zip(&sizes).any(|(b, (rb, rows))| b.len() < rb * rows)
        {
            self.planes = sizes.iter().map(|(rb, rows)| self.metal.buffer(rb * rows)).collect::<Result<_>>()?;
        }
        for (i, &(rb, rows)) in sizes.iter().enumerate() {
            let dst = self.planes[i].bytes_mut();
            for r in 0..rows {
                // SAFETY: the decoder's plane has `rows` rows of at least `rb` bytes, `pitch`
                // apart, kept while `pic` lives (all of this call).
                let src = unsafe { std::slice::from_raw_parts(ptrs[i].add(r * pitches[i]), rb) };
                dst[r * rb..(r + 1) * rb].copy_from_slice(src);
            }
        }
        let addrs = self.planes.iter().map(Buffer::address).chain(std::iter::repeat(0)).take(3).collect();
        Ok((addrs, sizes.iter().map(|s| s.0).collect()))
    }
}

impl State {
    /// `src` (8- or 10-bit) upscaled by Sharpsight's network into `dst` (twice its size,
    /// packed the same way), from this frame and the two before (`pts` a frame after the
    /// last continues; anything else starts again): the GPU's time.
    fn upscale(
        &mut self,
        src: &Rgba,
        dst: &Buffer,
        ultra: bool,
        strength: f32,
        pts: f64,
        frame_time: f64,
    ) -> Result<f32> {
        let Store::Metal(buffer) = &src.pixels else { bail!("the picture isn't in Metal's memory") };
        let net = if ultra { UpscaleNet::Full } else { UpscaleNet::Half };
        let up = Upscaler::get(net)?;
        let mut bufs = match self.ours.take() {
            Some(b) if b.fits(net, src.width, src.height) => b,
            _ => {
                self.ours_last = None;
                up.buffers(src.width, src.height)?
            }
        };
        let step = match self.ours_last {
            Some(t) if (t - pts).abs() < 1e-6 => Step::Same,
            Some(t) if pts > t && pts - t < 1.5 * frame_time => Step::Next,
            _ => Step::Restart,
        };
        self.ours_last = Some(pts);
        let ten_bit = src.pixel == Pixel::Rgb10a2;
        let s = Picture { buffer, width: src.width, height: src.height, pitch: src.pitch, ten_bit };
        let o = Picture { buffer: dst, width: src.width * 2, height: src.height * 2, pitch: src.pitch * 2, ten_bit };
        let mut batch = self.metal.batch()?;
        up.apply(&mut batch, &s, &o, &mut bufs, strength, step)?;
        let ms = batch.finish()?;
        self.ours = Some(bufs);
        Ok(ms)
    }
}

/// The kernels' argument structs, from `Yuv`'s bytes and what follows it.
fn args(yuv: &[u8], rest: &[&[u8]]) -> Vec<u8> {
    let mut a = yuv.to_vec();
    for r in rest {
        a.extend_from_slice(r);
    }
    // Structs end on 8 bytes (they hold pointers).
    a.resize(a.len().next_multiple_of(8), 0);
    a
}

impl Gpu {
    pub(super) fn process_metal(
        &mut self,
        frame: &Frame,
        mut slot: Slot,
        enhance: &Enhance,
        target: (u32, u32),
        run: &Run,
    ) -> Result<Processed> {
        if self.metal.is_none() && self.failed.is_none() {
            match State::new() {
                Ok(s) => self.metal = Some(s),
                Err(e) => self.failed = Some(format!("{e:#}")),
            }
        }
        let Some(g) = &mut self.metal else {
            bail!("the GPU can't be used: {}", self.failed.as_deref().unwrap_or("?"));
        };
        let l = frame.layout;
        let Src::Picture(pic) = &frame.src else { bail!("only decoded pictures play on Metal so far") };
        let Planes::Host { ptrs, pitches } = &pic.planes else { bail!("a picture in CUDA memory, on a Mac") };
        let started = Instant::now();
        let (addrs, packed) = g.upload(&l, ptrs, pitches)?;
        let upload_ms = started.elapsed().as_secs_f32() * 1000.0;

        let colours = l.colours;
        let (mut t, encoding) = self.screen.target(&colours, false);
        t.chroma_from_luma = if enhance.chroma_from_luma { 1.0 } else { 0.0 };
        if enhance.enabled {
            t.deband = enhance.deband;
        }
        let stage = ColourStage::plan(&colours, &t);
        let deep = l.bits > 8 || stage.is_some() || t.deband > 0.0;
        let (w, h) = (l.width, l.height);
        // Sharpsight's upscaler, as on NVIDIA: shown bigger than the video (or
        // supersampling), to twice its size. It takes 8- or 10-bit SDR.
        let ours = enhance.enabled
            && enhance.upscale.family == Family::Sharpsight
            && g.ours_failed.is_none()
            && matches!(encoding, Encoding::Gamma | Encoding::Srgb)
            && match upscale_size(enhance, (w, h), target) {
                Some((uw, uh)) if uw > w && uh > h => true,
                _ => enhance.upscale.ours_supersample && w * 2 <= 8192 && h * 2 <= 8192,
            };
        if !ours {
            g.ours = None;
            g.converted = None;
        }
        let pixel = match (ours, deep) {
            (true, true) => Pixel::Rgb10a2,
            (_, false) => Pixel::Rgba8,
            (false, true) => Pixel::RgbaF16,
        };
        let pitch = w as usize * pixel.bytes();
        let len = pitch * h as usize;
        // The slot's buffer (what was shown) holds what's shown again: the converted
        // picture, or upscaling, the upscale (the converted picture's then kept here).
        let recycled = match slot.enhanced.take() {
            Some(Rgba { pixels: Store::Metal(b), .. }) => Some(b),
            _ => None,
        };
        let fit = |b: Option<Buffer>, len: usize| -> Result<Buffer> {
            match b {
                Some(b) if b.len() >= len => Ok(b),
                _ => g.metal.buffer(len),
            }
        };
        let (out, mut big) = if ours {
            (fit(g.converted.take(), len)?, Some(fit(recycled, len * 4)?))
        } else {
            (fit(recycled, len)?, None)
        };

        let mut yuv = YuvPicture { colours, ..Converter::picture(&l, &addrs, &packed) };
        let mut batch = g.metal.batch()?;
        let mut uses: Vec<(&Buffer, Use)> = g.planes.iter().map(|b| (b, Use::Read)).collect();
        if t.chroma_from_luma > 0.0 && l.chroma_shift != (0, 0) {
            let bytes = Kernels::proxy_bytes(&yuv);
            if g.proxy.as_ref().is_none_or(|b| b.len() < bytes) {
                g.proxy = Some(g.metal.buffer(bytes)?);
            }
            let proxy = g.proxy.as_ref().expect("just made");
            let a = args(&yuv.args_bytes(&t, 0), &[&proxy.address().to_ne_bytes()]);
            let (cw, ch) = (w.div_ceil(1 << l.chroma_shift.0), h.div_ceil(1 << l.chroma_shift.1));
            let mut u = uses.clone();
            u.push((proxy, Use::Write));
            batch.dispatch(&g.proxy_k, &a, cw, ch, &u);
            yuv.proxy = proxy.address();
            uses.push((proxy, Use::Read));
        }
        g.frame = g.frame.wrapping_add(1);
        // Deep sources, colours worked on and debanded gradients land between 8-bit steps.
        let dither: f32 = if l.bits > 8 || stage.is_some() || t.deband > 0.0 { 1.0 } else { 0.0 };
        let a = args(
            &yuv.args_bytes(&t, g.frame),
            &[
                &out.address().to_ne_bytes(),
                &(pitch as i32).to_ne_bytes(),
                &dither.to_ne_bytes(),
                &g.frame.to_ne_bytes(),
            ],
        );
        uses.push((&out, Use::Write));
        let k = match pixel {
            Pixel::RgbaF16 => &g.rgbaf16,
            Pixel::Rgb10a2 => &g.rgb10a2,
            Pixel::Rgba8 => &g.rgba8,
        };
        batch.dispatch(k, &a, w, h, &uses);
        drop(uses);
        let convert_ms = batch.finish()?;

        let mut upscale_ms = None;
        let mut chain = format!("shown as it is ({}; the enhancements aren't on Macs yet)", g.metal.name());
        let mut shown = Rgba { width: w, height: h, pitch, pixel, encoding, pixels: Store::Metal(out) };
        if let Some(dst) = big.take() {
            let ultra = Family::Sharpsight.step(enhance.upscale.level) == 1;
            let strength = enhance.upscale.strength.clamp(0.0, 1.0);
            match g.upscale(&shown, &dst, ultra, strength, frame.pts, run.frame_time) {
                Ok(ms) => {
                    let Store::Metal(converted) = std::mem::replace(&mut shown.pixels, Store::Metal(dst)) else {
                        unreachable!("made as Metal's")
                    };
                    g.converted = Some(converted);
                    (shown.width, shown.height, shown.pitch) = (w * 2, h * 2, pitch * 2);
                    upscale_ms = Some(ms);
                    chain = format!(
                        "Sharpsight's upscaler ({}) to twice the size ({:.0}%), on {}",
                        if ultra { "Ultra" } else { "Normal" },
                        strength * 100.0,
                        g.metal.name()
                    );
                    // Slower than the frames come, for a second's worth: off, saying why.
                    if f64::from(ms) > run.frame_time * 1000.0 * 0.9 {
                        g.slow += 1;
                        if f64::from(g.slow) * run.frame_time > 1.0 {
                            g.ours_failed = Some(format!(
                                "too slow on this Mac at {w}x{h}: {ms:.0} ms a frame, which has {:.0}",
                                run.frame_time * 1000.0
                            ));
                            g.ours = None;
                        }
                    } else {
                        g.slow = 0;
                    }
                }
                Err(e) => {
                    log::warn!("Sharpsight's upscaler on Metal: {e:#}");
                    g.ours_failed = Some(format!("{e:#}"));
                    g.ours = None;
                }
            }
        }
        if let Some(why) = &g.ours_failed
            && enhance.enabled
            && enhance.upscale.family == Family::Sharpsight
        {
            chain = format!("{chain} (Sharpsight's upscaler is off: {why})");
        }
        let (ow, oh) = (shown.width, shown.height);
        slot.enhanced = Some(shown);
        slot.source = None;
        let info = FrameInfo {
            stages: Stages {
                decode: run.decode_ms,
                deint: frame.deint_ms,
                upload: Some(upload_ms),
                convert: convert_ms,
                upscale: upscale_ms,
                ..Stages::default()
            },
            skipped: 0,
            source_size: (w, h),
            region: None,
            output_size: (ow, oh),
            path: run.path.clone(),
            format: format!(
                "{} {} {}",
                l.describe(),
                l.matrix.name(),
                if l.full_range { "full range" } else { "limited range" }
            ),
            fields: frame.note.clone(),
            rate: frame.rate,
            colour: describe_colour(&colours, &t, stage.as_ref()),
            precision: if deep { "16-bit float".into() } else { "8-bit".into() },
            measured_peak: None,
            hdr_out: matches!(encoding, Encoding::ScRgb | Encoding::Pq),
            hdr_source: colours.transfer.is_hdr(),
            hdr_error: None,
            chain,
            vsr_error: None,
            rebuilt: false,
            enhanced: upscale_ms.is_some(),
            bars: None,
            steady: None,
            shown_rate: None,
            framegen: None,
            auto: None,
        };
        Ok((slot, info, Vec::new(), false))
    }
}
