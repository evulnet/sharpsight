//! The deinterlacing kernels (`shaders/deint.metal`, ss-cuda's `kernels/deint.cu` ported): a
//! motion-adaptive deinterlacer, and the comb and difference measurements inverse telecine
//! decides by. Each works on one plane of raw samples; frames handed to one call share a
//! pitch. The same API as ss-cuda's `deint`, with Metal buffers for device pointers and a
//! [`Batch`] for the stream.

use std::sync::OnceLock;

use anyhow::{Result, anyhow};

use crate::{Args, Batch, Buffer, Metal, Pipeline, Use};

/// A plane's shape: samples a row (twice the chroma width for interleaved chroma), rows,
/// bytes a sample (1, or 2 for more than 8 bits), and bytes a row in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub width: u32,
    pub height: u32,
    pub bytes: u32,
    pub pitch: usize,
}

/// Which rows a field is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parity {
    /// Even rows (0, 2, ...).
    Top,
    /// Odd rows.
    Bottom,
}

impl Parity {
    pub fn other(self) -> Self {
        match self {
            Parity::Top => Parity::Bottom,
            Parity::Bottom => Parity::Top,
        }
    }
}

/// Where block motion is kept: 16 bytes a 16x16 block, in rows `stride` blocks long.
#[derive(Clone, Copy)]
pub struct Motion<'a> {
    pub buffer: &'a Buffer,
    pub stride: u32,
}

impl Motion<'_> {
    /// Blocks a row, and bytes, for a plane of `width` by `height`.
    pub fn size(width: u32, height: u32) -> (u32, usize) {
        let (bw, bh) = (width.div_ceil(16), height.div_ceil(16));
        (bw, bw as usize * bh as usize * 16)
    }
}

/// Bytes [`Deint::comb`] writes.
pub const COMB_BYTES: usize = 8;
/// Bytes [`Deint::frame_diff`] writes.
pub const DIFF_BYTES: usize = 16;

pub struct Deint {
    bwdif: Pipeline,
    mc_search: Pipeline,
    comb: Pipeline,
    frame_diff: Pipeline,
}

/// The `Field` struct's bytes (deint.metal).
#[allow(clippy::too_many_arguments)]
fn field_args(
    shape: Shape,
    prev: &Buffer,
    cur: &Buffer,
    next: &Buffer,
    out: Option<&Buffer>,
    keep: Parity,
    first: bool,
    maxv: i32,
    step: i32,
    motion: Option<Motion>,
    learned: i32,
) -> Vec<u8> {
    Args::new()
        .ptr(prev)
        .ptr(cur)
        .ptr(next)
        .ptr_or_null(out)
        .i32(shape.pitch as i32)
        .i32(shape.width as i32)
        .i32(shape.height as i32)
        .i32(shape.bytes as i32)
        .i32((keep == Parity::Bottom) as i32)
        .i32(first as i32)
        .i32(maxv)
        .i32(step)
        .ptr_or_null(motion.map(|m| m.buffer))
        .i32(motion.map_or(0, |m| m.stride as i32))
        .i32(learned)
        .done()
}

/// The `Weave` struct's bytes: `top` and `bottom` from `offset` bytes in, and the
/// measurement into `out` at `out_offset`.
fn weave_args(
    shape: Shape,
    top: &Buffer,
    bottom: &Buffer,
    offset: usize,
    thresh: u32,
    out: &Buffer,
    at: usize,
) -> Vec<u8> {
    let mut a = Vec::with_capacity(48);
    a.extend_from_slice(&(top.address() + offset as u64).to_ne_bytes());
    a.extend_from_slice(&(bottom.address() + offset as u64).to_ne_bytes());
    for v in [shape.pitch as i32, shape.width as i32, shape.height as i32, shape.bytes as i32] {
        a.extend_from_slice(&v.to_ne_bytes());
    }
    a.extend_from_slice(&((thresh << (8 * (shape.bytes - 1))) as i32).to_ne_bytes());
    a.extend_from_slice(&0i32.to_ne_bytes());
    a.extend_from_slice(&(out.address() + at as u64).to_ne_bytes());
    a
}

impl Deint {
    pub fn get() -> Result<&'static Deint> {
        static D: OnceLock<Result<Deint, String>> = OnceLock::new();
        D.get_or_init(|| Self::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
    }

    fn load() -> Result<Self> {
        let m = Metal::get()?;
        Ok(Self {
            bwdif: m.pipeline("bwdif")?,
            mc_search: m.pipeline("mc_search")?,
            comb: m.pipeline("comb")?,
            frame_diff: m.pipeline("frame_diff")?,
        })
    }

    /// One field of `cur` made a whole frame at `out`: `keep`'s rows from `cur`, the others
    /// filled in from it and from `prev` and `next` (the frames either side). `first`: the
    /// field is `cur`'s earlier one. `edge_step`: where things move, rows are filled in along
    /// edges, comparing samples this far apart (1, or 2 for interleaved chroma); 0 doesn't.
    /// `learned`: they're filled in by the trained interpolator instead (1; 2: and it's taken
    /// over motion compensation that's off from it; 3: the temporal network, with motion).
    ///
    /// All four must hold a plane of `shape`; `out` mustn't be one of the others.
    #[allow(clippy::too_many_arguments)]
    pub fn bwdif(
        &self,
        batch: &mut Batch,
        shape: Shape,
        prev: &Buffer,
        cur: &Buffer,
        next: &Buffer,
        out: &Buffer,
        keep: Parity,
        first: bool,
        motion: Option<Motion>,
        edge_step: u32,
        learned: u32,
    ) {
        let maxv = if shape.bytes == 1 { 255 } else { 65535 };
        let a =
            field_args(shape, prev, cur, next, Some(out), keep, first, maxv, edge_step as i32, motion, learned as i32);
        let mut uses = vec![(prev, Use::Read), (cur, Use::Read), (next, Use::Read), (out, Use::Write)];
        if let Some(m) = motion {
            uses.push((m.buffer, Use::Read));
        }
        // A thread to a pair of rows.
        batch.dispatch(&self.bwdif, &a, shape.width, shape.height.div_ceil(2), &uses);
    }

    /// Each 16x16 block's motion a field, for the field of `cur` that isn't `keep` to be
    /// filled in by [`bwdif`](Self::bwdif) (with the same `first`), into `motion` (which
    /// must hold [`Motion::size`]'s bytes for `shape`).
    #[allow(clippy::too_many_arguments)]
    pub fn mc_search(
        &self,
        batch: &mut Batch,
        shape: Shape,
        prev: &Buffer,
        cur: &Buffer,
        next: &Buffer,
        keep: Parity,
        first: bool,
        motion: Motion,
    ) {
        let a = field_args(shape, prev, cur, next, None, keep, first, 0, 0, Some(motion), 0);
        let uses = [(prev, Use::Read), (cur, Use::Read), (next, Use::Read), (motion.buffer, Use::Write)];
        // A threadgroup (16x16 threads) a 16x16 block.
        let groups = (shape.width.div_ceil(16), shape.height.div_ceil(16));
        batch.dispatch_groups(&self.mc_search, &a, groups, (16, 16), &uses);
    }

    /// How combed the frame woven from `top`'s even rows and `bottom`'s odd rows is, into
    /// `out` at byte `at` ([`COMB_BYTES`], zeroed first by the caller): the most combed
    /// 16x16 block's count of combed samples (0 to 256), and the total, as 32-bit words.
    /// `thresh` is in 8-bit units.
    #[allow(clippy::too_many_arguments)]
    pub fn comb(
        &self,
        batch: &mut Batch,
        shape: Shape,
        top: &Buffer,
        bottom: &Buffer,
        thresh: u32,
        out: &Buffer,
        at: usize,
    ) {
        let a = weave_args(shape, top, bottom, 0, thresh, out, at);
        let uses = [(top, Use::Read), (bottom, Use::Read), (out, Use::Write)];
        let groups = (shape.width.div_ceil(16), shape.height.div_ceil(16));
        batch.dispatch_groups(&self.comb, &a, groups, (16, 16), &uses);
    }

    /// The sum of absolute differences between `a` and `b` (in 8-bit units), each read from
    /// `offset` bytes in (a field's first row), into `out` at byte `at` ([`DIFF_BYTES`],
    /// zeroed first): the largest 16x16 block's (32 bits), then the total (64 bits, at byte 8).
    #[allow(clippy::too_many_arguments)]
    pub fn frame_diff(
        &self,
        batch: &mut Batch,
        shape: Shape,
        a: &Buffer,
        b: &Buffer,
        offset: usize,
        out: &Buffer,
        at: usize,
    ) {
        let w = weave_args(shape, a, b, offset, 0, out, at);
        let uses = [(a, Use::Read), (b, Use::Read), (out, Use::Write)];
        let groups = (shape.width.div_ceil(16), shape.height.div_ceil(16));
        batch.dispatch_groups(&self.frame_diff, &w, groups, (16, 16), &uses);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plane of `w` by `h` 8-bit samples, packed, from `f(x, y)`.
    fn plane(m: &Metal, w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Buffer {
        let mut b = m.buffer((w * h) as usize).unwrap();
        for y in 0..h {
            for x in 0..w {
                b.bytes_mut()[(y * w + x) as usize] = f(x, y);
            }
        }
        b
    }

    fn shape(w: u32, h: u32) -> Shape {
        Shape { width: w, height: h, bytes: 1, pitch: w as usize }
    }

    /// A still picture with detail (horizontal and diagonal lines, a gradient).
    fn still(x: u32, y: u32) -> u8 {
        let v = 40 + (x * 3 + y * 2) % 150;
        if (x + y) % 23 < 3 || y % 17 == 5 { 230 } else { v as u8 }
    }

    #[test]
    fn args_match_the_kernels() {
        let m = Metal::get().expect("Metal");
        let b = m.buffer(16).unwrap();
        let s = shape(4, 4);
        assert_eq!(field_args(s, &b, &b, &b, None, Parity::Top, true, 255, 1, None, 0).len(), 5 * 8 + 10 * 4);
        assert_eq!(weave_args(s, &b, &b, 0, 9, &b, 0).len(), 3 * 8 + 6 * 4);
    }

    #[test]
    fn bwdif_keeps_a_still_picture() {
        let m = Metal::get().expect("Metal");
        let d = Deint::get().expect("kernels");
        let (w, h) = (96u32, 64u32);
        let pic = plane(m, w, h, still);
        let (a, b) = (plane(m, w, h, still), plane(m, w, h, still));
        let motion_buf = m.buffer(Motion::size(w, h).1).unwrap();
        for (learned, mc) in [(0, false), (1, false), (2, false), (3, true)] {
            for keep in [Parity::Top, Parity::Bottom] {
                for first in [true, false] {
                    let out = m.buffer((w * h) as usize).unwrap();
                    let mut batch = m.batch().unwrap();
                    let motion = mc.then_some(Motion { buffer: &motion_buf, stride: Motion::size(w, h).0 });
                    if let Some(mo) = motion {
                        d.mc_search(&mut batch, shape(w, h), &a, &pic, &b, keep, first, mo);
                    }
                    d.bwdif(&mut batch, shape(w, h), &a, &pic, &b, &out, keep, first, motion, 1, learned);
                    batch.finish().unwrap();
                    // Nothing moved: the missing rows are the fields either side's (the same
                    // picture), and the kept rows are copied, so it's all the picture again.
                    let (got, want) = (out.bytes(), pic.bytes());
                    for y in 0..h {
                        for x in 0..w {
                            let i = (y * w + x) as usize;
                            assert_eq!(got[i], want[i], "learned {learned} {keep:?} first {first}: ({x}, {y})");
                        }
                    }
                    if mc {
                        // Still: no motion found anywhere.
                        let v = motion_buf
                            .bytes()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|c| i32::from_ne_bytes(*c))
                            .collect::<Vec<_>>();
                        for blk in v.chunks(4) {
                            assert_eq!((blk[0], blk[1]), (0, 0), "motion {blk:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bwdif_fills_a_moving_field_from_itself() {
        // `cur`'s fields differ (its kept rows a flat 100, the others 200), and its neighbours
        // are unlike either: the missing rows can't be taken from the neighbours, and the
        // kept field's flat, so they're filled in flat too.
        let m = Metal::get().expect("Metal");
        let d = Deint::get().expect("kernels");
        let (w, h) = (64u32, 32u32);
        let cur = plane(m, w, h, |_, y| if y % 2 == 0 { 100 } else { 200 });
        let prev = plane(m, w, h, |x, _| (x * 4) as u8);
        let next = plane(m, w, h, |x, _| 255 - (x * 4) as u8);
        for learned in [0, 1] {
            let out = m.buffer((w * h) as usize).unwrap();
            let mut batch = m.batch().unwrap();
            d.bwdif(&mut batch, shape(w, h), &prev, &cur, &next, &out, Parity::Top, true, None, 1, learned);
            batch.finish().unwrap();
            for (i, &v) in out.bytes().iter().enumerate() {
                assert!((v as i32 - 100).abs() <= 1, "learned {learned}: ({}, {}) is {v}", i as u32 % w, i as u32 / w);
            }
        }
    }

    #[test]
    fn comb_and_frame_diff_measure_a_woven_picture() {
        let m = Metal::get().expect("Metal");
        let d = Deint::get().expect("kernels");
        let (w, h) = (64u32, 48u32);
        // Two flat frames, 50 and 150: woven, every row swings by 100 (all combed but the two
        // rows at either end); each alone, nothing is.
        let a = plane(m, w, h, |_, _| 50);
        let b = plane(m, w, h, |_, _| 150);
        let out = m.buffer(2 * COMB_BYTES + 2 * DIFF_BYTES).unwrap();
        let mut batch = m.batch().unwrap();
        d.comb(&mut batch, shape(w, h), &a, &b, 9, &out, 0);
        d.comb(&mut batch, shape(w, h), &a, &a, 9, &out, COMB_BYTES);
        // The whole frames; and the bottom field alone (every other row, from row 1).
        d.frame_diff(&mut batch, shape(w, h), &a, &b, 0, &out, 2 * COMB_BYTES);
        let field = Shape { height: h / 2, pitch: 2 * w as usize, ..shape(w, h) };
        d.frame_diff(&mut batch, field, &a, &b, w as usize, &out, 2 * COMB_BYTES + DIFF_BYTES);
        batch.finish().unwrap();
        let words = out.bytes().as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect::<Vec<_>>();
        // Rows 2 to h - 3 combed: a full block has all 256.
        assert_eq!(words[0], 256);
        assert_eq!(words[1], w * (h - 4));
        assert_eq!(&words[2..4], &[0, 0]);
        let total = |i: usize| u64::from(words[i]) | (u64::from(words[i + 1]) << 32);
        assert_eq!(words[4], 256 * 100);
        assert_eq!(total(6), u64::from(w * h) * 100);
        assert_eq!(words[8], 16 * 16 * 100);
        assert_eq!(total(10), u64::from(w * h / 2) * 100);
    }

    #[test]
    fn frame_diff_carries_into_the_high_word() {
        let m = Metal::get().expect("Metal");
        let d = Deint::get().expect("kernels");
        // 4096 x 4200 samples differing by 255: 4.39e9, past 32 bits.
        let (w, h) = (4096u32, 4200u32);
        let a = m.buffer((w * h) as usize).unwrap();
        let mut b = m.buffer((w * h) as usize).unwrap();
        b.bytes_mut().fill(255);
        let out = m.buffer(DIFF_BYTES).unwrap();
        let mut batch = m.batch().unwrap();
        d.frame_diff(&mut batch, shape(w, h), &a, &b, 0, &out, 0);
        batch.finish().unwrap();
        let words = out.bytes().as_chunks::<4>().0.iter().map(|c| u32::from_ne_bytes(*c)).collect::<Vec<_>>();
        assert_eq!(u64::from(words[2]) | (u64::from(words[3]) << 32), u64::from(w * h) * 255);
    }

    /// GPU time a field (all three planes of 4:2:0, as the player does them), at 720x480 and
    /// 1920x1080, each way of filling in.
    #[test]
    #[ignore]
    fn speed() {
        let m = Metal::get().expect("Metal");
        let d = Deint::get().expect("kernels");
        for (w, h) in [(720u32, 480u32), (1920, 1080)] {
            let noise =
                |x: u32, y: u32, t: u32| ((x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503) ^ (t * 977)) >> 7) as u8;
            let planes = |t: u32| {
                [(w, h), (w / 2, h / 2), (w / 2, h / 2)]
                    .map(|(pw, ph)| plane(m, pw, ph, |x, y| noise(x + t * 3, y, t).wrapping_add(((x + y) * 2) as u8)))
            };
            let (p, c, n) = (planes(0), planes(1), planes(2));
            let out = [(w, h), (w / 2, h / 2), (w / 2, h / 2)].map(|(pw, ph)| m.buffer((pw * ph) as usize).unwrap());
            let mbuf = m.buffer(Motion::size(w, h).1).unwrap();
            for (name, learned, mc) in
                [("edges", 0, false), ("learned", 1, false), ("motion compensated, temporal", 3, true)]
            {
                let mut times = Vec::new();
                for _ in 0..30 {
                    let mut batch = m.batch().unwrap();
                    for i in 0..3 {
                        let (pw, ph) = if i == 0 { (w, h) } else { (w / 2, h / 2) };
                        let s = shape(pw, ph);
                        let motion = (mc && i == 0).then_some(Motion { buffer: &mbuf, stride: Motion::size(pw, ph).0 });
                        if let Some(mo) = motion {
                            d.mc_search(&mut batch, s, &p[i], &c[i], &n[i], Parity::Top, true, mo);
                        }
                        let l = if i == 0 { learned } else { 0 };
                        d.bwdif(&mut batch, s, &p[i], &c[i], &n[i], &out[i], Parity::Top, true, motion, 1, l);
                    }
                    times.push(batch.finish().unwrap());
                }
                times.sort_by(f32::total_cmp);
                println!("{w}x{h} {name}: {:.3} ms a field (median of 30)", times[15]);
            }
            let metrics = m.buffer(3 * COMB_BYTES + 3 * DIFF_BYTES).unwrap();
            let mut times = Vec::new();
            for _ in 0..30 {
                let mut batch = m.batch().unwrap();
                for k in 0..3 {
                    d.comb(&mut batch, shape(w, h), &c[0], &p[0], 9, &metrics, k * COMB_BYTES);
                }
                let field = Shape { height: h / 2, pitch: 2 * w as usize, ..shape(w, h) };
                for k in 0..3 {
                    d.frame_diff(&mut batch, field, &c[0], &p[0], 0, &metrics, 3 * COMB_BYTES + k * DIFF_BYTES);
                }
                times.push(batch.finish().unwrap());
            }
            times.sort_by(f32::total_cmp);
            println!("{w}x{h} measurements: {:.3} ms a picture (median of 30)", times[15]);
        }
    }
}
