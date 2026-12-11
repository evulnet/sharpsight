//! The engine's GPU work on macOS, on Metal (`sharpsight-metal`): the decoded picture's
//! planes into Metal's memory; denoising, motion deblur and skin texture on its luma;
//! converted to RGBA as on NVIDIA (the same kernel, ported, and the same colour maths);
//! Sharpsight's upscaler; Sharpsight's frame generation (on our own optical flow, where
//! NVIDIA's has the flow hardware); and handed to the display.

use anyhow::{Result, bail};
use sharpsight_metal::interp::{self as minterp, FlowEffort};
use sharpsight_metal::luma::{LumaBuffers, LumaFilter, LumaNet, LumaPicture, Plane};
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
    thumb: Pipeline,
    measure: Pipeline,
    /// HDR: the last frame's measurement (two floats, read after it's done), and its
    /// blocks, if it was measured.
    measured: Option<Buffer>,
    measured_blocks: Option<u32>,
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
    /// Denoising, motion deblur and skin texture (in [`LUMA_NETS`]' order): their memory
    /// (with the frames before), the time of the frame each last ran on, and why one's off.
    luma: [Option<LumaBuffers>; 3],
    luma_last: [Option<f64>; 3],
    luma_failed: [Option<String>; 3],
    /// Steadying, while it's on.
    steady: Option<SteadyPass>,
    /// Frame generation, while it's on, and why it couldn't start (for what it was for).
    frame_gen: Option<FrameGenPass>,
    frame_gen_failed: Option<(FrameGenKey, String)>,
    /// Cuts: a tiny picture of each frame (while frame generation's on), the last one's
    /// luma, and how many were found.
    cut_small: Option<Buffer>,
    cut_last: Option<Vec<u8>>,
    cuts: u64,
}

/// What frame generation's for: size, pixel format and quality.
type FrameGenKey = (u32, u32, Pixel, FrameGenQuality);

/// Frame generation for one size, format and quality: the motion finder, and the last two
/// frames (copies: the slots' pictures go to the display).
struct FrameGenPass {
    key: FrameGenKey,
    maker: minterp::InBetween,
    previous: Buffer,
    current: Buffer,
    /// The time of the frame in `current`, if there's one.
    at: Option<f64>,
    /// The gaps between frames have differed from the average: a variable frame rate.
    variable: bool,
}

impl FrameGenPass {
    fn new(metal: &Metal, key: FrameGenKey, len: usize) -> Result<Self> {
        let (w, h, _, quality) = key;
        let effort = match quality {
            FrameGenQuality::Low => FlowEffort::LOW,
            FrameGenQuality::Medium => FlowEffort::MEDIUM,
            FrameGenQuality::High => FlowEffort::HIGH,
        };
        Ok(Self {
            key,
            maker: minterp::InBetween::new((w, h), effort)?,
            previous: metal.buffer(len)?,
            current: metal.buffer(len)?,
            at: None,
            variable: false,
        })
    }
}

/// Steadying shaky video: a small picture of each frame (in memory the CPU reads), the
/// motion found in it, and the crop window's place for the frame it last ran on.
struct SteadyPass {
    size: (u32, u32),
    small: Buffer,
    steady: crate::steady::Steady,
    last: Option<(f64, (f32, f32))>,
}

/// The networks on the luma, in the order they run (as on NVIDIA): denoising first (it was
/// trained on the luma as it comes, noise and compression together), then motion deblur,
/// then skin texture.
const LUMA_NETS: [LumaNet; 3] = [LumaNet::Denoise, LumaNet::Deblur, LumaNet::Skin];

impl State {
    fn new() -> Result<Self> {
        let metal = Metal::get()?;
        Ok(Self {
            metal,
            proxy_k: metal.pipeline("luma_proxy")?,
            rgba8: metal.pipeline("yuv_to_rgba8")?,
            rgb10a2: metal.pipeline("yuv_to_rgb10a2")?,
            rgbaf16: metal.pipeline("yuv_to_rgbaf16")?,
            thumb: metal.pipeline("yuv_to_rgba8_thumb")?,
            measure: metal.pipeline("measure_pq")?,
            measured: None,
            measured_blocks: None,
            planes: Vec::new(),
            proxy: None,
            frame: 0,
            ours: None,
            ours_last: None,
            ours_failed: None,
            converted: None,
            slow: 0,
            luma: [None, None, None],
            luma_last: [None; 3],
            luma_failed: [None, None, None],
            steady: None,
            frame_gen: None,
            frame_gen_failed: None,
            cut_small: None,
            cut_last: None,
            cuts: 0,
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
    /// Network `i` of [`LUMA_NETS`] on the luma (the decoded plane, or network `from`'s
    /// output), `strength` of it: the GPU's time. Its output's in `self.luma[i]`.
    #[allow(clippy::too_many_arguments)]
    fn luma_net(
        &mut self,
        i: usize,
        from: Option<usize>,
        l: &Layout,
        packed: &[usize],
        strength: f32,
        pts: f64,
        frame_time: f64,
    ) -> Result<f32> {
        let net = LUMA_NETS[i];
        let f = LumaFilter::get(net)?;
        let (before, rest) = self.luma.split_at_mut(i);
        let y = match from {
            Some(j) => before[j].as_ref().expect("ran before").out(),
            None => Plane { buffer: &self.planes[0], pitch: packed[0] },
        };
        let pic = LumaPicture {
            y,
            u: Plane { buffer: &self.planes[1], pitch: packed[1] },
            v: (!l.interleaved).then(|| Plane { buffer: &self.planes[2], pitch: packed[2] }),
            width: l.width,
            height: l.height,
            bytes: l.bytes,
            bits: l.bits,
            msb_aligned: l.msb_aligned,
            full_range: l.full_range,
            chroma_shift: l.chroma_shift,
            interleaved: l.interleaved,
        };
        let mut step = match self.luma_last[i] {
            Some(t) if (t - pts).abs() < 1e-6 => Step::Same,
            Some(t) if pts > t && pts - t < 1.5 * frame_time => Step::Next,
            _ => Step::Restart,
        };
        if !rest[0].as_ref().is_some_and(|b| b.fits(net, &pic)) {
            rest[0] = None;
            rest[0] = Some(f.buffers(&pic)?);
            step = Step::Restart;
        }
        let mut batch = self.metal.batch()?;
        f.apply(&mut batch, &pic, rest[0].as_mut().expect("just made"), strength, step)?;
        let ms = batch.finish()?;
        self.luma_last[i] = Some(pts);
        Ok(ms)
    }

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
        spare: &mut Vec<Slot>,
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
        let started = Instant::now();
        // Decoded pictures, and the field stage's frames (in Metal buffers already, done:
        // each of its batches is finished), are copied into `planes` the same way, so the
        // passes after don't need to know which it was. In shared memory it's a CPU copy.
        let (mut addrs, mut packed) = match &frame.src {
            Src::Picture(pic) => {
                let Planes::Host { ptrs, pitches } = &pic.planes else { bail!("a picture in CUDA memory, on a Mac") };
                g.upload(&l, ptrs, pitches)?
            }
            Src::Gpu(buf) => {
                let ptrs: Vec<*const u8> = buf.buffers().iter().map(|b| b.bytes().as_ptr()).collect();
                g.upload(&l, &ptrs, &buf.pitches())?
            }
        };
        let upload_ms = started.elapsed().as_secs_f32() * 1000.0;

        // Denoising, motion deblur and skin texture, each on the last one's luma, into a
        // plane of its own (the decoded frame's kept as it is: it can be shown again). Not
        // on PQ, whose steps are nothing like the SDR video they were trained on, or RGB.
        let strengths = [enhance.denoise, enhance.motion_deblur, enhance.skin];
        let mut luma_ms = [None; 3];
        let mut from = None;
        let usable = enhance.enabled
            && l.colours.transfer != Transfer::Pq
            && l.matrix != YuvMatrix::Gbr
            && g.planes.len() >= if l.interleaved { 2 } else { 3 };
        for i in 0..LUMA_NETS.len() {
            if !(usable && strengths[i] > 0.0 && g.luma_failed[i].is_none()) {
                g.luma[i] = None;
                g.luma_last[i] = None;
                continue;
            }
            match g.luma_net(i, from, &l, &packed, strengths[i], frame.pts, run.frame_time) {
                Ok(ms) => {
                    luma_ms[i] = Some(ms);
                    from = Some(i);
                }
                Err(e) => {
                    log::warn!("{:?} on Metal: {e:#}", LUMA_NETS[i]);
                    g.luma_failed[i] = Some(format!("{e:#}"));
                    g.luma[i] = None;
                }
            }
        }
        let luma = from.map(|i| g.luma[i].as_ref().expect("ran").out());
        if let Some(p) = &luma {
            (addrs[0], packed[0]) = (p.buffer.address(), p.pitch);
        }

        // HDR: how bright this scene is, to tone map for it, from the last frame's
        // measurement (as on NVIDIA: one frame late doesn't show, and the meter smooths).
        let mut colours = l.colours;
        let mut measured_peak = None;
        let measuring = colours.transfer == Transfer::Pq && self.screen.measure;
        if measuring {
            if let (Some(blocks), Some(b)) = (g.measured_blocks, &g.measured) {
                let b = b.bytes();
                let max = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
                let sum = f32::from_ne_bytes([b[4], b[5], b[6], b[7]]);
                let peak = self.meter.update(max, sum / blocks.max(1) as f32);
                let nits = sharpsight_cuda::kernels::pq_nits(peak).clamp(10.0, 10000.0);
                colours.peak = nits;
                measured_peak = Some(nits);
            }
            if g.measured.is_none() {
                g.measured = Some(g.metal.buffer(8)?);
            }
            // The last batch is done: it's free to zero for this one.
            g.measured.as_mut().expect("just made").bytes_mut().fill(0);
        } else {
            g.measured_blocks = None;
        }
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
        // Steadying: a small picture of it, to find the camera's motion in.
        let steadying = enhance.enabled && enhance.steady > 0.0 && w >= 64 && h >= 64;
        if steadying {
            let size = (crate::steady::SMALL_W, ((crate::steady::SMALL_W * h) as f32 / w as f32).round() as u32);
            if g.steady.as_ref().is_none_or(|p| p.size != size) {
                g.steady = Some(SteadyPass {
                    size,
                    small: g.metal.buffer((size.0 * size.1 * 4) as usize)?,
                    steady: Default::default(),
                    last: None,
                });
            }
        } else {
            g.steady = None;
        }
        let mut batch = g.metal.batch()?;
        let mut uses: Vec<(&Buffer, Use)> = g.planes.iter().map(|b| (b, Use::Read)).collect();
        if let Some(p) = &luma {
            uses.push((p.buffer, Use::Read));
        }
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
        if let Some(p) = &g.steady {
            let row = p.size.0 * 4;
            let a = args(
                &yuv.args_bytes(&Target::SDR, 0),
                &[
                    &p.small.address().to_ne_bytes(),
                    &(row as i32).to_ne_bytes(),
                    &p.size.0.to_ne_bytes(),
                    &p.size.1.to_ne_bytes(),
                ],
            );
            uses.pop();
            uses.push((&p.small, Use::Write));
            batch.dispatch(&g.thumb, &a, p.size.0, p.size.1, &uses);
        }
        // Cuts, for frame generation: a tiny picture of each frame, to compare.
        let find_cuts = enhance.enabled && enhance.frame_gen.enabled;
        if !find_cuts {
            g.cut_small = None;
            g.cut_last = None;
        } else if g.cut_small.is_none() {
            g.cut_small = Some(g.metal.buffer((CUT_W * CUT_H * 4) as usize)?);
        }
        if let Some(c) = &g.cut_small {
            let a = args(
                &yuv.args_bytes(&Target::SDR, 0),
                &[
                    &c.address().to_ne_bytes(),
                    &((CUT_W * 4) as i32).to_ne_bytes(),
                    &CUT_W.to_ne_bytes(),
                    &CUT_H.to_ne_bytes(),
                ],
            );
            uses.pop();
            uses.push((c, Use::Write));
            batch.dispatch(&g.thumb, &a, CUT_W, CUT_H, &uses);
        }
        if measuring && let Some(m) = &g.measured {
            let a = args(&yuv.args_bytes(&Target::SDR, 0), &[&m.address().to_ne_bytes()]);
            let (bw, bh) = sharpsight_cuda::kernels::measure_blocks(w, h);
            uses.pop();
            uses.push((m, Use::Write));
            batch.dispatch(&g.measure, &a, bw, bh, &uses);
            g.measured_blocks = Some(bw * bh);
        }
        drop(uses);
        let convert_ms = batch.finish()?;

        // The crop window's place: the same as last time for the same frame again, from the
        // motion since the last for the next one, and from the middle otherwise.
        let steady_started = Instant::now();
        let steady = g.steady.as_mut().map(|p| {
            let margin = crate::steady::margin(enhance.steady);
            let offset = match p.last {
                Some((t, o)) if (t - frame.pts).abs() < 1e-6 => o,
                last => {
                    if !last.is_some_and(|(t, _)| frame.pts > t && frame.pts - t < 1.5 * run.frame_time) {
                        p.steady.reset();
                    }
                    let luma: Vec<u8> = p.small.bytes().as_chunks::<4>().0.iter().map(|c| c[1]).collect();
                    let small =
                        crate::steady::Small { width: p.size.0 as usize, height: p.size.1 as usize, luma: &luma };
                    p.steady.next(&small, run.frame_time, margin)
                }
            };
            p.last = Some((frame.pts, offset));
            [offset.0, offset.1, margin]
        });
        let steady_ms = steady.map(|_| steady_started.elapsed().as_secs_f32() * 1000.0);

        let mut upscale_ms = None;
        let mut chain = format!("shown at its own size, on {}", g.metal.name());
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
        for (i, why) in g.luma_failed.iter().enumerate() {
            if let Some(why) = why
                && usable
                && strengths[i] > 0.0
            {
                let name = ["denoising", "motion deblur", "skin texture"][i];
                chain = format!("{chain} ({name} is off: {why})");
            }
        }
        let (ow, oh) = (shown.width, shown.height);

        // Frame generation, after everything else: in-betweens of the last frame and this.
        // Its luma, roughly (green's most of it), for cuts.
        let small =
            g.cut_small.as_ref().map(|c| c.bytes().as_chunks::<4>().0.iter().map(|p| p[1]).collect::<Vec<u8>>());
        let cut = match &small {
            Some(now) => {
                let cut = g.cut_last.as_ref().is_some_and(|l| is_cut(l, now));
                g.cut_last = small.clone();
                cut
            }
            None => false,
        };
        let fps = 1.0 / run.frame_time;
        let most = most_between(ow, oh);
        let rate = if enhance.enabled {
            enhance.frame_gen.rate(fps, self.screen.refresh_hz, self.screen.speed, most)
        } else {
            None
        };
        let mut hidden = false;
        let mut shown_rate = None;
        let mut between = Vec::new();
        let mut framegen_ms = None;
        let framegen = if !enhance.enabled || !enhance.frame_gen.enabled {
            g.frame_gen = None;
            None
        } else if let Some(rate) = rate {
            let key = (ow, oh, shown.pixel, enhance.frame_gen.quality);
            let len = shown.pitch * oh as usize;
            if g.frame_gen.as_ref().is_none_or(|f| f.key != key)
                && g.frame_gen_failed.as_ref().is_none_or(|(k, _)| *k != key)
            {
                g.frame_gen = None;
                match FrameGenPass::new(g.metal, key, len) {
                    Ok(f) => {
                        g.frame_gen = Some(f);
                        g.frame_gen_failed = None;
                    }
                    Err(e) => {
                        log::warn!("frame generation: {e:#}");
                        g.frame_gen_failed = Some((key, format!("{e:#}")));
                    }
                }
            }
            let metal = g.metal;
            match &mut g.frame_gen {
                Some(f) => {
                    let Store::Metal(buf) = &shown.pixels else { unreachable!("made as Metal's") };
                    let fp = match shown.pixel {
                        Pixel::Rgba8 => minterp::FramePixel::Rgba8,
                        Pixel::Rgb10a2 => minterp::FramePixel::Rgb10a2,
                        Pixel::RgbaF16 => minterp::FramePixel::RgbaF16,
                    };
                    let pitch = shown.pitch;
                    fn frame_ref(
                        buffer: &Buffer,
                        pitch: usize,
                        size: (u32, u32),
                        pixel: minterp::FramePixel,
                    ) -> minterp::FrameRef<'_> {
                        minterp::FrameRef { buffer, pitch, width: size.0, height: size.1, pixel }
                    }
                    std::mem::swap(&mut f.previous, &mut f.current);
                    let mut batch = metal.batch()?;
                    minterp::copy(&mut batch, buf, &f.current, len)?;
                    let before = f.at.replace(frame.pts);
                    let gap = before.map(|b| frame.pts - b);
                    f.maker.push(&mut batch, frame_ref(&f.current, pitch, (ow, oh), fp), before.is_some() && !cut)?;
                    if cut {
                        g.cuts += 1;
                    }
                    if let Some(gap) = gap
                        && !run.after_skip
                        && !f.variable
                        && gap > 0.0
                        && gap < 0.5
                        && (gap / run.frame_time - 1.0).abs() > 0.1
                    {
                        log::debug!(
                            "frame generation: a gap of {:.1} ms, the average's {:.1}: a variable frame rate",
                            gap * 1000.0,
                            run.frame_time * 1000.0
                        );
                        f.variable = true;
                    }
                    // As on NVIDIA: a long gap's still a gap with a variable frame rate,
                    // and otherwise frames passed over; none after frames were skipped.
                    let longest = if f.variable { 0.5 } else { (run.frame_time * 2.5).max(0.1) };
                    if run.playing
                        && !run.compare
                        && !cut
                        && !run.after_skip
                        && let (Some(b), Some(gap)) = (before, gap)
                        && gap > 0.0
                        && gap < longest
                    {
                        let (times, end_shown) = between_times(b, gap, rate, fps, !f.variable, most);
                        hidden = !end_shown && !times.is_empty();
                        for t in times {
                            let mut s = spare.pop().unwrap_or_default();
                            let out = match s.enhanced.take() {
                                Some(Rgba { pixels: Store::Metal(b), .. }) if b.len() >= len => b,
                                _ => metal.buffer(len)?,
                            };
                            f.maker.at(
                                &mut batch,
                                frame_ref(&f.previous, pitch, (ow, oh), fp),
                                frame_ref(&f.current, pitch, (ow, oh), fp),
                                frame_ref(&out, pitch, (ow, oh), fp),
                                t as f32,
                            )?;
                            s.enhanced = Some(Rgba {
                                width: ow,
                                height: oh,
                                pitch,
                                pixel: shown.pixel,
                                encoding: shown.encoding,
                                pixels: Store::Metal(out),
                            });
                            s.source = None;
                            between.push((b + gap * t, s));
                        }
                    }
                    let ms = batch.finish()?;
                    if !between.is_empty() {
                        framegen_ms = Some(ms);
                    }
                    if run.playing && !run.compare {
                        shown_rate = Some(rate * self.screen.speed);
                    }
                    Some(describe_frame_gen(fps, rate, self.screen.speed, enhance.frame_gen.quality, g.cuts, true))
                }
                None => {
                    Some(format!("couldn't start: {}", g.frame_gen_failed.as_ref().map_or("?", |(_, e)| e.as_str())))
                }
            }
        } else {
            g.frame_gen = None;
            let speed = self.screen.speed;
            Some(format!(
                "off: the video's {:.0} fps as played, and the display shows {:.0}: nothing to add",
                fps * speed,
                self.screen.refresh_hz * speed
            ))
        };
        slot.enhanced = Some(shown);
        slot.source = None;
        let info = FrameInfo {
            stages: Stages {
                decode: run.decode_ms,
                deint: frame.deint_ms,
                upload: Some(upload_ms),
                convert: convert_ms,
                upscale: upscale_ms,
                denoise: luma_ms[0],
                deblur: luma_ms[1],
                skin: luma_ms[2],
                steady: steady_ms,
                framegen: framegen_ms,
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
            measured_peak,
            hdr_out: matches!(encoding, Encoding::ScRgb | Encoding::Pq),
            hdr_source: colours.transfer.is_hdr(),
            hdr_error: None,
            chain,
            vsr_error: None,
            rebuilt: false,
            enhanced: upscale_ms.is_some() || luma_ms.iter().any(Option::is_some),
            bars: None,
            steady,
            shown_rate,
            framegen,
            auto: None,
        };
        Ok((slot, info, between, hidden))
    }
}
