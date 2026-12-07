//! The deinterlacing kernels (`kernels/deint.cu`): a motion-adaptive deinterlacer, and the
//! comb and difference measurements inverse telecine decides by. Each works on one plane of
//! raw samples; frames handed to one call share a pitch.

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::kernels::{Function, Module, arg};
use crate::{Cuda, DevicePtr, Stream};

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

#[repr(C)]
struct FieldArgs {
    prev: u64,
    cur: u64,
    next: u64,
    out: u64,
    pitch: i32,
    width: i32,
    height: i32,
    bytes: i32,
    parity: i32,
    first: i32,
    maxv: i32,
    step: i32,
    vectors: u64,
    vstride: i32,
    learned: i32,
}

#[repr(C)]
struct WeaveArgs {
    top: u64,
    bottom: u64,
    pitch: i32,
    width: i32,
    height: i32,
    bytes: i32,
    thresh: i32,
    pad: i32,
}

/// Where block motion is kept: 16 bytes a 16x16 block, in rows `stride` blocks long.
#[derive(Debug, Clone, Copy)]
pub struct Motion {
    pub ptr: DevicePtr,
    pub stride: u32,
}

impl Motion {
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
    bwdif: Function,
    mc_search: Function,
    comb: Function,
    frame_diff: Function,
    _module: Module,
}

impl Deint {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Deint> {
        static D: OnceLock<Result<Deint, String>> = OnceLock::new();
        D.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/deint.ptx"), "the deinterlacing kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self {
            bwdif: m.function("bwdif")?,
            mc_search: m.function("mc_search")?,
            comb: m.function("comb")?,
            frame_diff: m.function("frame_diff")?,
            _module: m,
        })
    }

    /// One field of `cur` made a whole frame at `out`: `keep`'s rows from `cur`, the others
    /// filled in from it and from `prev` and `next` (the frames either side). `first`: the
    /// field is `cur`'s earlier one. `edge_step`: where things move, rows are filled in along
    /// edges (not only straight up and down), comparing samples this far apart (1, or 2 for
    /// interleaved chroma); 0 doesn't. `learned`: they're filled in by the trained
    /// interpolator instead (1; 2: and it's taken over motion compensation that's off from it).
    ///
    /// # Safety
    /// All four must hold a plane of `shape` and stay valid until the stream's past this.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bwdif(
        &self,
        stream: &Stream,
        shape: Shape,
        prev: DevicePtr,
        cur: DevicePtr,
        next: DevicePtr,
        out: DevicePtr,
        keep: Parity,
        first: bool,
        motion: Option<Motion>,
        edge_step: u32,
        learned: u32,
    ) -> Result<()> {
        let edge_step = edge_step as i32;
        let mut a = FieldArgs {
            prev,
            cur,
            next,
            out,
            pitch: shape.pitch as i32,
            width: shape.width as i32,
            height: shape.height as i32,
            bytes: shape.bytes as i32,
            parity: (keep == Parity::Bottom) as i32,
            first: first as i32,
            maxv: if shape.bytes == 1 { 255 } else { 65535 },
            step: edge_step,
            vectors: motion.map_or(0, |m| m.ptr),
            vstride: motion.map_or(0, |m| m.stride as i32),
            learned: learned as i32,
        };
        let mut args = [arg(&mut a)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        // A thread to a pair of rows.
        unsafe { self.bwdif.launch_2d(stream, shape.width, shape.height.div_ceil(2), &mut args) }
    }

    /// Each 16x16 block's motion a field, for the field of `cur` that isn't `keep` to be
    /// filled in by [`bwdif`](Self::bwdif) (with the same `first`), into `motion`.
    ///
    /// # Safety
    /// As for `bwdif`; `motion` must hold [`Motion::bytes`] for `shape`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mc_search(
        &self,
        stream: &Stream,
        shape: Shape,
        prev: DevicePtr,
        cur: DevicePtr,
        next: DevicePtr,
        keep: Parity,
        first: bool,
        motion: Motion,
    ) -> Result<()> {
        let mut a = FieldArgs {
            prev,
            cur,
            next,
            out: 0,
            pitch: shape.pitch as i32,
            width: shape.width as i32,
            height: shape.height as i32,
            bytes: shape.bytes as i32,
            parity: (keep == Parity::Bottom) as i32,
            first: first as i32,
            maxv: 0,
            step: 0,
            vectors: motion.ptr,
            vstride: motion.stride as i32,
            learned: 0,
        };
        let mut args = [arg(&mut a)];
        // One CUDA block (16x16 threads) a 16x16 block.
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.mc_search.launch_2d(stream, shape.width, shape.height, &mut args) }
    }

    /// How combed the frame woven from `top`'s even rows and `bottom`'s odd rows is, into
    /// `out` ([`COMB_BYTES`], zeroed first by the caller): the most combed 16x16 block's
    /// count of combed samples (0 to 256), and the total, as 32-bit words. `thresh` is in
    /// 8-bit units.
    ///
    /// # Safety
    /// As for [`bwdif`](Self::bwdif); `out` must hold [`COMB_BYTES`].
    pub unsafe fn comb(
        &self,
        stream: &Stream,
        shape: Shape,
        top: DevicePtr,
        bottom: DevicePtr,
        thresh: u32,
        out: DevicePtr,
    ) -> Result<()> {
        let mut a = weave_args(shape, top, bottom, thresh);
        let mut out = out;
        let mut args = [arg(&mut a), arg(&mut out)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.comb.launch_2d(stream, shape.width, shape.height, &mut args) }
    }

    /// The sum of absolute differences between `a` and `b` (in 8-bit units), into `out`
    /// ([`DIFF_BYTES`], zeroed first): the largest 16x16 block's (32 bits), then the total
    /// (64 bits, at byte 8).
    ///
    /// # Safety
    /// As for [`comb`](Self::comb), with [`DIFF_BYTES`].
    pub unsafe fn frame_diff(
        &self,
        stream: &Stream,
        shape: Shape,
        a: DevicePtr,
        b: DevicePtr,
        out: DevicePtr,
    ) -> Result<()> {
        let mut w = weave_args(shape, a, b, 0);
        let mut out = out;
        let mut args = [arg(&mut w), arg(&mut out)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.frame_diff.launch_2d(stream, shape.width, shape.height, &mut args) }
    }
}

fn weave_args(shape: Shape, top: DevicePtr, bottom: DevicePtr, thresh: u32) -> WeaveArgs {
    WeaveArgs {
        top,
        bottom,
        pitch: shape.pitch as i32,
        width: shape.width as i32,
        height: shape.height as i32,
        bytes: shape.bytes as i32,
        thresh: (thresh << (8 * (shape.bytes - 1))) as i32,
        pad: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_match_the_kernels() {
        assert_eq!(std::mem::size_of::<FieldArgs>(), 5 * 8 + 10 * 4);
        assert_eq!(std::mem::size_of::<WeaveArgs>(), 2 * 8 + 6 * 4);
    }
}
