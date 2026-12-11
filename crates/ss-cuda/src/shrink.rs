//! Shrinking the picture first (`kernels/shrink.cu`), as it comes from the decoder, when
//! it's shown well below its size: the planes made smaller in their own format, luma in
//! linear light, so everything after works on the pixels shown.

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::kernels::{Function, Module, Transfer, YuvMatrix, YuvPicture, arg};
use crate::{Cuda, DeviceBuffer, DevicePtr, Stream};

#[repr(C)]
struct ShrinkArgs {
    src: u64,
    dst: u64,
    src_pitch: i32,
    dst_pitch: i32,
    sw: i32,
    sh: i32,
    dw: i32,
    dh: i32,
    comps: i32,
    bytes: i32,
    shift: i32,
    maxcode: i32,
    light: i32,
    lo: f32,
    range: f32,
}

/// The planes of a shrunk picture, made for one size and format.
pub struct ShrinkBuffers {
    key: (u32, u32, u32, (u32, u32), bool),
    planes: Vec<(DeviceBuffer, usize)>,
}

/// Each plane's size in samples (UV pairs as one) and samples a pixel: luma, then chroma.
fn plane_dims(w: u32, h: u32, shift: (u32, u32), interleaved: bool) -> Vec<(u32, u32, u32)> {
    let (cw, ch) = (w.div_ceil(1 << shift.0), h.div_ceil(1 << shift.1));
    if interleaved { vec![(w, h, 1), (cw, ch, 2)] } else { vec![(w, h, 1), (cw, ch, 1), (cw, ch, 1)] }
}

impl ShrinkBuffers {
    pub fn new(cuda: &'static Cuda, width: u32, height: u32, yuv: &YuvPicture) -> Result<Self> {
        let planes = plane_dims(width, height, yuv.chroma_shift, yuv.interleaved)
            .into_iter()
            .map(|(w, h, comps)| DeviceBuffer::rows(cuda, (w * comps * yuv.bytes) as usize, h as usize))
            .collect::<Result<_>>()?;
        Ok(Self { key: Self::key_for(width, height, yuv), planes })
    }

    fn key_for(width: u32, height: u32, yuv: &YuvPicture) -> (u32, u32, u32, (u32, u32), bool) {
        (width, height, yuv.bytes, yuv.chroma_shift, yuv.interleaved)
    }

    /// Made for shrinking pictures like `yuv` to this size.
    pub fn fits(&self, width: u32, height: u32, yuv: &YuvPicture) -> bool {
        self.key == Self::key_for(width, height, yuv)
    }

    /// GPU memory in use.
    pub fn len(&self) -> usize {
        self.planes.iter().map(|(b, _)| b.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Shrinker {
    plane: Function,
    _module: Module,
}

impl Shrinker {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Shrinker> {
        static S: OnceLock<Result<Shrinker, String>> = OnceLock::new();
        S.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/shrink.ptx"), "the shrinking kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self { plane: m.function("shrink_plane")?, _module: m })
    }

    /// `yuv` shrunk to `width` by `height` into `bufs`; returns the planes and their pitches
    /// (as `yuv.planes`, the third unused for UV pairs).
    ///
    /// # Safety
    /// `yuv`'s planes must stay valid until the stream's past this, and `bufs` until it's
    /// past whatever reads the planes returned.
    pub unsafe fn apply(
        &self,
        stream: &Stream,
        yuv: &YuvPicture,
        width: u32,
        height: u32,
        bufs: &ShrinkBuffers,
    ) -> Result<([DevicePtr; 3], [usize; 3])> {
        anyhow::ensure!(bufs.fits(width, height, yuv), "the shrinking buffers are for another size");
        let container = yuv.bytes * 8;
        let maxcode = (1u32 << yuv.bits) - 1;
        let light = match yuv.colours.transfer {
            Transfer::Gamma | Transfer::Srgb => 1,
            Transfer::Pq => 2,
            Transfer::Hlg | Transfer::Linear => 0,
        };
        let (lo, range) = if yuv.full_range {
            (0.0, maxcode as f32)
        } else {
            let s = (1u32 << (yuv.bits - 8)) as f32;
            (16.0 * s, 219.0 * s)
        };
        let src = plane_dims(yuv.width, yuv.height, yuv.chroma_shift, yuv.interleaved);
        let dst = plane_dims(width, height, yuv.chroma_shift, yuv.interleaved);
        let (mut planes, mut pitches) = ([0; 3], [0; 3]);
        for (i, ((s, d), (buf, pitch))) in src.iter().zip(&dst).zip(&bufs.planes).enumerate() {
            // Luma's in linear light, and RGB video's planes all are; chroma isn't.
            let lit = i == 0 || yuv.matrix == YuvMatrix::Gbr;
            let mut a = ShrinkArgs {
                src: yuv.planes[i],
                dst: buf.ptr(),
                src_pitch: yuv.pitches[i] as i32,
                dst_pitch: *pitch as i32,
                sw: s.0 as i32,
                sh: s.1 as i32,
                dw: d.0 as i32,
                dh: d.1 as i32,
                comps: s.2 as i32,
                bytes: yuv.bytes as i32,
                shift: if yuv.msb_aligned { (container - yuv.bits) as i32 } else { 0 },
                maxcode: maxcode as i32,
                light: if lit { light } else { 0 },
                lo,
                range,
            };
            let mut args = [arg(&mut a)];
            // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
            unsafe { self.plane.launch_2d(stream, d.0, d.1, &mut args)? };
            (planes[i], pitches[i]) = (buf.ptr(), *pitch);
        }
        Ok((planes, pitches))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_match_the_kernel() {
        // Padded to 8, as the kernel's struct is.
        assert_eq!(std::mem::size_of::<ShrinkArgs>(), 2 * 8 + 11 * 4 + 2 * 4 + 4);
    }

    #[test]
    fn chroma_planes_follow_the_subsampling() {
        assert_eq!(plane_dims(1919, 1081, (1, 1), true), vec![(1919, 1081, 1), (960, 541, 2)]);
        assert_eq!(plane_dims(1920, 1080, (1, 0), false), vec![(1920, 1080, 1), (960, 1080, 1), (960, 1080, 1)]);
    }
}
