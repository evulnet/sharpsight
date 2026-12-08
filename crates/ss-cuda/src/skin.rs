//! Skin texture (`kernels/skin.cu`): a small trained network that puts back the fine texture
//! a phone's noise reduction takes off skin, where the colour's a skin tone. It writes a new
//! luma plane; chroma's left as it is.

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::kernels::{Function, Module, YuvPicture, arg};
use crate::{Cuda, DeviceBuffer, DevicePtr, Stream};

#[repr(C)]
struct SkinArgs {
    y: u64,
    u: u64,
    v: u64,
    pitch_y: i32,
    pitch_c: i32,
    width: i32,
    height: i32,
    bytes: i32,
    sx: i32,
    sy: i32,
    interleaved: i32,
    maxcode: i32,
    shift: i32,
    full: i32,
    strength: f32,
    flags: u64,
    fstride: i32,
    pitch_out: i32,
    a: u64,
    b: u64,
    out: u64,
}

/// The memory a picture's size needs: what the layers keep, and the luma written.
pub struct SkinBuffers {
    width: u32,
    height: u32,
    bytes: u32,
    flags: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    out: DeviceBuffer,
    pitch: usize,
}

impl SkinBuffers {
    pub fn new(cuda: &'static Cuda, width: u32, height: u32, bytes: u32) -> Result<Self> {
        let (bw, bh) = (width.div_ceil(16) as usize, height.div_ceil(16) as usize);
        let channels = width as usize * height as usize * 16 * 2;
        let (flags, a, b) =
            (DeviceBuffer::new(cuda, bw * bh)?, DeviceBuffer::new(cuda, channels)?, DeviceBuffer::new(cuda, channels)?);
        let (out, pitch) = DeviceBuffer::rows(cuda, (width * bytes) as usize, height as usize)?;
        // Read outside the blocks worked on, where they reach nothing that's kept: only
        // never anything but numbers.
        // SAFETY: ours, just made, of those sizes.
        unsafe {
            cuda.memset(a.ptr(), 0, channels)?;
            cuda.memset(b.ptr(), 0, channels)?;
        }
        Ok(Self { width, height, bytes, flags, a, b, out, pitch })
    }

    /// Made for pictures like this.
    pub fn fits(&self, yuv: &YuvPicture) -> bool {
        (self.width, self.height, self.bytes) == (yuv.width, yuv.height, yuv.bytes)
    }

    /// GPU memory in use.
    pub fn len(&self) -> usize {
        self.flags.len() + self.a.len() + self.b.len() + self.out.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Skin {
    flags: Function,
    layers: [Function; 4],
    out: Function,
    _module: Module,
}

impl Skin {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Skin> {
        static S: OnceLock<Result<Skin, String>> = OnceLock::new();
        S.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/skin.ptx"), "the skin texture kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self {
            flags: m.function("skin_flags")?,
            layers: [m.function("skin_l0")?, m.function("skin_l1")?, m.function("skin_l2")?, m.function("skin_l3")?],
            out: m.function("skin_out")?,
            _module: m,
        })
    }

    /// `yuv`'s luma with texture put on its skin, `strength` (0 to 1, or a little over) of
    /// what the network makes, written to `bufs`; returns where, and its pitch.
    ///
    /// # Safety
    /// `yuv`'s planes must stay valid until the stream's past this, and `bufs` until it's
    /// past whatever reads the plane returned.
    pub unsafe fn apply(
        &self,
        stream: &Stream,
        yuv: &YuvPicture,
        bufs: &SkinBuffers,
        strength: f32,
    ) -> Result<(DevicePtr, usize)> {
        anyhow::ensure!(bufs.fits(yuv), "the skin texture's buffers are for another size");
        let container = yuv.bytes * 8;
        let mut a = SkinArgs {
            y: yuv.planes[0],
            u: yuv.planes[1],
            v: yuv.planes[2],
            pitch_y: yuv.pitches[0] as i32,
            pitch_c: yuv.pitches[1] as i32,
            width: yuv.width as i32,
            height: yuv.height as i32,
            bytes: yuv.bytes as i32,
            sx: yuv.chroma_shift.0 as i32,
            sy: yuv.chroma_shift.1 as i32,
            interleaved: i32::from(yuv.interleaved),
            maxcode: ((1u32 << yuv.bits) - 1) as i32,
            shift: if yuv.msb_aligned { (container - yuv.bits) as i32 } else { 0 },
            full: i32::from(yuv.full_range),
            strength,
            flags: bufs.flags.ptr(),
            fstride: yuv.width.div_ceil(16) as i32,
            pitch_out: bufs.pitch as i32,
            a: bufs.a.ptr(),
            b: bufs.b.ptr(),
            out: bufs.out.ptr(),
        };
        let mut args = [arg(&mut a)];
        let (w, h) = (yuv.width, yuv.height);
        // SAFETY: the arguments match the kernels'; the caller vouches for the memory. The
        // rest are a thread a pixel, in the 16x16 blocks `skin_flags` marks.
        unsafe {
            self.flags.launch_2d(stream, w, h, &mut args)?;
            self.layers[0].launch_2d(stream, w, h, &mut args)?;
            // The tensor cores' layers: 128 threads a 16x16 block.
            for l in &self.layers[1..] {
                l.launch(stream, (w.div_ceil(16), h.div_ceil(16)), (128, 1), &mut args)?;
            }
            self.out.launch_2d(stream, w, h, &mut args)?;
        }
        Ok((bufs.out.ptr(), bufs.pitch))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_match_the_kernel() {
        assert_eq!(std::mem::size_of::<SkinArgs>(), 3 * 8 + 12 * 4 + 8 + 2 * 4 + 3 * 8);
    }
}
