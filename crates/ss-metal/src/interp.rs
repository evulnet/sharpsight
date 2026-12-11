//! Frame generation on Metal (`shaders/interp.metal`): our own optical flow each way
//! between the last two frames, found once a pair, and frames at any t between them by
//! ss-cuda's interp.cu, ported. Where NVIDIA's flow hardware finds the motion there, a
//! Dense Inverse Search (without its variational refinement) finds it here.

use anyhow::{Result, ensure};

use crate::metal::{Args, Batch, Buffer, Metal, Pipeline, Use};

/// How a frame's pixels are stored (ss-cuda's interp::FramePixel).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePixel {
    Rgba8 = 0,
    /// 10 bits each of R (the low bits), G and B, and 2 of alpha.
    Rgb10a2 = 1,
    /// Half floats.
    RgbaF16 = 2,
}

impl FramePixel {
    pub fn bytes(self) -> usize {
        if self == Self::RgbaF16 { 8 } else { 4 }
    }
}

/// A frame in Metal's memory.
#[derive(Clone, Copy)]
pub struct FrameRef<'a> {
    pub buffer: &'a Buffer,
    pub pitch: usize,
    pub width: u32,
    pub height: u32,
    pub pixel: FramePixel,
}

impl FrameRef<'_> {
    fn args(&self, a: Args) -> Args {
        a.ptr(self.buffer).i32(self.pitch as i32).i32(self.width as i32).i32(self.height as i32).i32(self.pixel as i32)
    }
}

/// Pixels of disagreement between the flow and the flow back at which a frame's weight
/// falls to 1/e (ss-cuda's interp::SIGMA).
pub const SIGMA: f32 = 1.5;

/// The largest grey picture the flow's found on (ss-cuda's interp::FLOW_MAX).
pub const FLOW_MAX: (u32, u32) = (1920, 1088);

/// The size of the grey pictures the flow's found on, for frames of `frame`.
pub fn seen_size(frame: (u32, u32)) -> (u32, u32) {
    let s = (FLOW_MAX.0 as f32 / frame.0 as f32).min(FLOW_MAX.1 as f32 / frame.1 as f32).min(1.0);
    (((frame.0 as f32 * s).round() as u32).max(32), ((frame.1 as f32 * s).round() as u32).max(32))
}

/// How hard the flow's found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowEffort {
    /// The finest pyramid level searched (0 the grey picture, 1 half its size...): the
    /// flow's grid is 2 to this.
    pub finest: u32,
    /// Pixels between patches on each level.
    pub stride: u32,
    /// Gauss-Newton steps a patch, at most.
    pub iters: u32,
}

impl FlowEffort {
    pub const LOW: Self = Self { finest: 2, stride: 4, iters: 6 };
    pub const MEDIUM: Self = Self { finest: 1, stride: 4, iters: 8 };
    pub const HIGH: Self = Self { finest: 1, stride: 2, iters: 12 };
}

const PATCH: u32 = 8;

/// The levels' sizes, the grey picture's first, down to the last a few patches fit across.
fn levels(seen: (u32, u32)) -> Vec<(u32, u32)> {
    let mut v = vec![seen];
    loop {
        let (w, h) = *v.last().expect("one");
        let next = (w.div_ceil(2), h.div_ceil(2));
        if next.0.min(next.1) < 2 * PATCH {
            return v;
        }
        v.push(next);
    }
}

fn patches(size: (u32, u32), stride: u32) -> (u32, u32) {
    let n = |s: u32| (s - PATCH).div_ceil(stride) + 1;
    (n(size.0), n(size.1))
}

struct Kernels {
    grey: Pipeline,
    down: Pipeline,
    search: Pipeline,
    densify: Pipeline,
    out: Pipeline,
    blend: Pipeline,
}

impl Kernels {
    fn new(m: &Metal) -> Result<Self> {
        Ok(Self {
            grey: m.pipeline("flow_grey")?,
            down: m.pipeline("flow_down")?,
            search: m.pipeline("flow_search")?,
            densify: m.pipeline("flow_densify")?,
            out: m.pipeline("flow_out")?,
            blend: m.pipeline("interp_blend")?,
        })
    }
}

/// Copies `len` bytes (whole 4-byte words) of `src` to `dst`.
pub fn copy(batch: &mut Batch, src: &Buffer, dst: &Buffer, len: usize) -> Result<()> {
    ensure!(len.is_multiple_of(4) && src.len() >= len && dst.len() >= len, "a copy of whole words, in range");
    static K: std::sync::OnceLock<Result<Pipeline, String>> = std::sync::OnceLock::new();
    let k = K
        .get_or_init(|| Metal::get().and_then(|m| m.pipeline("frame_copy")).map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let n = (len / 4) as u32;
    let a = Args::new().ptr(src).ptr(dst).u32(n).done();
    batch.dispatch(k, &a, n.min(65536), n.div_ceil(65536), &[(src, Use::Read), (dst, Use::Write)]);
    Ok(())
}

/// Sharpsight's own frame generation for one frame size: the motion each way between the
/// last two frames, found once a pair, and frames at any t between them.
pub struct InBetween {
    k: Kernels,
    effort: FlowEffort,
    seen: (u32, u32),
    sizes: Vec<(u32, u32)>,
    /// Each frame's grey pyramid (two frames: the newest is `newest`).
    pyramids: [Vec<Buffer>; 2],
    /// Each patch's motion, and each pixel's, for the level being worked on (the finest's
    /// size), twice (the level above's is read while this one's written).
    patches: Buffer,
    dense: [Buffer; 2],
    /// The flow each way, as the blend takes it (S10.5 pairs).
    f01: Buffer,
    f10: Buffer,
    flow_size: (u32, u32),
    newest: usize,
    pair: bool,
    found: bool,
}

impl InBetween {
    /// For frames of `frame` pixels, finding motion with `effort`.
    pub fn new(frame: (u32, u32), effort: FlowEffort) -> Result<Self> {
        let m = Metal::get()?;
        let seen = seen_size(frame);
        let sizes = levels(seen);
        let finest = (effort.finest as usize).min(sizes.len() - 1);
        let effort = FlowEffort { finest: finest as u32, ..effort };
        let pyramid = || sizes.iter().map(|(w, h)| m.buffer((w * h * 4) as usize)).collect::<Result<Vec<_>>>();
        let pyramids = [pyramid()?, pyramid()?];
        let flow_size = sizes[finest];
        let (gw, gh) = patches(flow_size, effort.stride);
        let pixels = (flow_size.0 * flow_size.1) as usize;
        let dense = [m.buffer(pixels * 8)?, m.buffer(pixels * 8)?];
        let flow = || m.buffer(pixels * 4);
        let (f01, f10) = (flow()?, flow()?);
        Ok(Self {
            k: Kernels::new(m)?,
            effort,
            seen,
            sizes,
            pyramids,
            patches: m.buffer((gw * gh * 8) as usize)?,
            dense,
            f01,
            f10,
            flow_size,
            newest: 1,
            pair: false,
            found: false,
        })
    }

    /// The flow's grid: grey picture pixels a vector.
    pub fn grid(&self) -> u32 {
        1 << self.effort.finest
    }

    /// Takes the next frame (`follows` if it follows on from the last one, not after a seek
    /// or a cut): its grey pyramid, for the motion to and from the one before.
    pub fn push(&mut self, batch: &mut Batch, frame: FrameRef, follows: bool) -> Result<()> {
        let next = 1 - self.newest;
        let p = &self.pyramids[next];
        let (w, h) = self.sizes[0];
        let a = frame.args(Args::new()).ptr(&p[0]).i32(w as i32).i32(h as i32).done();
        batch.dispatch(&self.k.grey, &a, w, h, &[(frame.buffer, Use::Read), (&p[0], Use::Write)]);
        for l in 1..self.sizes.len() {
            let ((sw, sh), (dw, dh)) = (self.sizes[l - 1], self.sizes[l]);
            let a = Args::new()
                .ptr(&p[l - 1])
                .ptr(&p[l])
                .i32(sw as i32)
                .i32(sh as i32)
                .i32(dw as i32)
                .i32(dh as i32)
                .done();
            batch.dispatch(&self.k.down, &a, dw, dh, &[(&p[l - 1], Use::Read), (&p[l], Use::Write)]);
        }
        self.newest = next;
        self.pair = follows;
        self.found = false;
        Ok(())
    }

    /// Whether there's a pair to make frames between.
    pub fn ready(&self) -> bool {
        self.pair
    }

    /// The motion from pyramid `from` to `to`, into `out`.
    fn flow(&self, batch: &mut Batch, from: usize, to: usize, out: &Buffer) {
        let (a, b) = (&self.pyramids[from], &self.pyramids[to]);
        let finest = self.effort.finest as usize;
        let stride = self.effort.stride;
        let mut prev: Option<(usize, (u32, u32))> = None;
        for l in (finest..self.sizes.len()).rev() {
            let (w, h) = self.sizes[l];
            let (gw, gh) = patches((w, h), stride);
            let dst = (l - finest) % 2;
            let prev_buf = prev.map(|(i, _)| &self.dense[i]);
            let (pw, ph) = prev.map_or((0, 0), |(_, s)| s);
            let args = Args::new()
                .ptr(&a[l])
                .ptr(&b[l])
                .i32(w as i32)
                .i32(h as i32)
                .ptr_or_null(prev_buf)
                .i32(pw as i32)
                .i32(ph as i32)
                .ptr(&self.patches)
                .i32(gw as i32)
                .i32(gh as i32)
                .i32(stride as i32)
                .i32(self.effort.iters as i32)
                .done();
            let mut uses = vec![(&a[l], Use::Read), (&b[l], Use::Read), (&self.patches, Use::Write)];
            if let Some(p) = prev_buf {
                uses.push((p, Use::Read));
            }
            batch.dispatch(&self.k.search, &args, gw, gh, &uses);
            let args = Args::new()
                .ptr(&a[l])
                .ptr(&b[l])
                .i32(w as i32)
                .i32(h as i32)
                .ptr(&self.patches)
                .i32(gw as i32)
                .i32(gh as i32)
                .i32(stride as i32)
                .ptr(&self.dense[dst])
                .done();
            let uses =
                [(&a[l], Use::Read), (&b[l], Use::Read), (&self.patches, Use::Read), (&self.dense[dst], Use::Write)];
            batch.dispatch(&self.k.densify, &args, w, h, &uses);
            prev = Some((dst, (w, h)));
        }
        let (dst, (w, h)) = prev.expect("a level");
        let args = Args::new()
            .ptr(&self.dense[dst])
            .i32(w as i32)
            .i32(h as i32)
            .ptr(out)
            .i32((w * 4) as i32)
            .f32(self.grid() as f32)
            .done();
        batch.dispatch(&self.k.out, &args, w, h, &[(&self.dense[dst], Use::Read), (out, Use::Write)]);
    }

    fn find_motion(&mut self, batch: &mut Batch) {
        let (before, next) = (1 - self.newest, self.newest);
        self.flow(batch, before, next, &self.f01);
        self.flow(batch, next, before, &self.f10);
        self.found = true;
    }

    fn flow_args(&self, a: Args, flow: &Buffer, frame: (u32, u32)) -> Args {
        let (gw, gh) = self.flow_size;
        a.ptr(flow)
            .i32((gw * 4) as i32)
            .i32(gw as i32)
            .i32(gh as i32)
            .f32(frame.0 as f32 / gw as f32)
            .f32(frame.1 as f32 / gh as f32)
            .f32(frame.0 as f32 / self.seen.0 as f32)
            .f32(frame.1 as f32 / self.seen.1 as f32)
            .end_struct()
    }

    /// The frame at `t` between the last two pushed, `a` (the earlier) and `b`, into `out`
    /// (the motion first, if this pair's not had it found).
    pub fn at(&mut self, batch: &mut Batch, a: FrameRef, b: FrameRef, out: FrameRef, t: f32) -> Result<()> {
        ensure!(self.pair, "no pair of frames to make one between");
        let size = |f: &FrameRef| (f.width, f.height, f.pixel);
        ensure!(size(&a) == size(&out) && size(&b) == size(&out), "interpolation's frames are all one size and format");
        if !self.found {
            self.find_motion(batch);
        }
        let frame = (out.width, out.height);
        let args = out.args(b.args(a.args(Args::new())));
        let args = self.flow_args(self.flow_args(args, &self.f01, frame), &self.f10, frame);
        let args = args.f32(t.clamp(0.0, 1.0)).f32(SIGMA).done();
        let uses = [
            (a.buffer, Use::Read),
            (b.buffer, Use::Read),
            (&self.f01, Use::Read),
            (&self.f10, Use::Read),
            (out.buffer, Use::Write),
        ];
        batch.dispatch(&self.k.blend, &args, out.width, out.height, &uses);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A busy picture without repeats (value noise, several octaves): luma at any (x, y).
    fn scene(x: f32, y: f32) -> f32 {
        fn hash(x: i32, y: i32) -> f32 {
            let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841);
            h ^= h >> 13;
            h = h.wrapping_mul(0x85eb_ca6b);
            h ^= h >> 16;
            (h & 0xffff) as f32 / 65535.0
        }
        fn noise(x: f32, y: f32) -> f32 {
            let (x0, y0) = (x.floor(), y.floor());
            let (ax, ay) = (x - x0, y - y0);
            let (sx, sy) = (ax * ax * (3.0 - 2.0 * ax), ay * ay * (3.0 - 2.0 * ay));
            let (i, j) = (x0 as i32, y0 as i32);
            let top = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * sx;
            let bottom = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * sx;
            top + (bottom - top) * sy
        }
        let mut v = 0.0;
        for (scale, weight) in [(97.0, 0.4), (41.0, 0.3), (17.0, 0.2), (7.0, 0.1)] {
            v += weight * noise(x / scale, y / scale);
        }
        16.0 + 219.0 * v
    }

    fn frame(m: &Metal, w: u32, h: u32, dx: f32, dy: f32) -> Buffer {
        let mut b = m.buffer((w * h * 4) as usize).unwrap();
        for (i, p) in b.bytes_mut().chunks_mut(4).enumerate() {
            let (x, y) = ((i as u32 % w) as f32, (i as u32 / w) as f32);
            let v = scene(x - dx, y - dy).round() as u8;
            p.copy_from_slice(&[v, v, v, 255]);
        }
        b
    }

    fn mean_error(f: &Buffer, size: (u32, u32), want: (f32, f32)) -> f32 {
        let (gw, gh) = size;
        let v: Vec<i16> = f.bytes().chunks(2).map(|c| i16::from_ne_bytes([c[0], c[1]])).collect();
        let mut sum = 0.0;
        let mut n = 0;
        // Away from the edges, where what came in or went out can't be matched.
        for y in gh / 8..gh * 7 / 8 {
            for x in gw / 8..gw * 7 / 8 {
                let i = 2 * (y * gw + x) as usize;
                let (fx, fy) = (v[i] as f32 / 32.0, v[i + 1] as f32 / 32.0);
                sum += ((fx - want.0).powi(2) + (fy - want.1).powi(2)).sqrt();
                n += 1;
            }
        }
        sum / n as f32
    }

    /// A picture moved by a known amount: the motion found each way, and its cost.
    /// cargo test -p sharpsight-metal --release -- --ignored --nocapture flow_finds_known_motion
    #[test]
    #[ignore]
    fn flow_finds_known_motion() {
        let m = Metal::get().unwrap();
        let (w, h) = (1920u32, 1080u32);
        for (dx, dy) in [(3.25f32, -1.5f32), (17.6, 9.3), (-41.0, 12.5)] {
            let (fa, fb) = (frame(m, w, h, 0.0, 0.0), frame(m, w, h, dx, dy));
            for (name, effort) in [("low", FlowEffort::LOW), ("medium", FlowEffort::MEDIUM), ("high", FlowEffort::HIGH)]
            {
                let mut ib = InBetween::new((w, h), effort).unwrap();
                let r =
                    |b| FrameRef { buffer: b, pitch: (w * 4) as usize, width: w, height: h, pixel: FramePixel::Rgba8 };
                let mut batch = m.batch().unwrap();
                ib.push(&mut batch, r(&fa), false).unwrap();
                ib.push(&mut batch, r(&fb), true).unwrap();
                batch.finish().unwrap();
                let mut t = Vec::new();
                for _ in 0..10 {
                    let mut batch = m.batch().unwrap();
                    ib.find_motion(&mut batch);
                    t.push(batch.finish().unwrap());
                }
                t.sort_by(f32::total_cmp);
                let e01 = mean_error(&ib.f01, ib.flow_size, (dx, dy));
                let e10 = mean_error(&ib.f10, ib.flow_size, (-dx, -dy));
                println!("moved ({dx}, {dy}), {name}: off by {e01:.3} and {e10:.3} px; both ways {:.2} ms", t[5]);
                assert!(e01 < 0.5 && e10 < 0.5, "the flow's off");
            }
        }
    }

    /// Halfway between a picture and it moved 8 pixels is it moved 4.
    #[test]
    #[ignore]
    fn in_between_lands_halfway() {
        let m = Metal::get().unwrap();
        let (w, h) = (1280u32, 720u32);
        let (fa, fb, want) = (frame(m, w, h, 0.0, 0.0), frame(m, w, h, 8.0, 0.0), frame(m, w, h, 4.0, 0.0));
        let out = m.buffer((w * h * 4) as usize).unwrap();
        let r = |b| FrameRef { buffer: b, pitch: (w * 4) as usize, width: w, height: h, pixel: FramePixel::Rgba8 };
        let mut ib = InBetween::new((w, h), FlowEffort::MEDIUM).unwrap();
        let mut batch = m.batch().unwrap();
        ib.push(&mut batch, r(&fa), false).unwrap();
        ib.push(&mut batch, r(&fb), true).unwrap();
        ib.at(&mut batch, r(&fa), r(&fb), r(&out), 0.5).unwrap();
        batch.finish().unwrap();
        let (mut moved, mut blended, mut n) = (0.0f64, 0.0f64, 0);
        for y in h / 8..h * 7 / 8 {
            for x in w / 8..w * 7 / 8 {
                let i = ((y * w + x) * 4) as usize;
                let (o, wnt) = (out.bytes()[i] as f64, want.bytes()[i] as f64);
                moved += (o - wnt).abs();
                blended += ((fa.bytes()[i] as f64 + fb.bytes()[i] as f64) / 2.0 - wnt).abs();
                n += 1;
            }
        }
        let (moved, blended) = (moved / n as f64, blended / n as f64);
        println!("halfway: off by {moved:.3} codes (a plain blend's off by {blended:.3})");
        assert!(moved < 1.0 && moved < blended / 4.0);
    }
}
