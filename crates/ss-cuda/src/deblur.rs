//! Motion deblur (`kernels/deblur.cu`): a trained network that takes some of a long
//! shutter's smear back off what moves, from the luma of the frame and the two before it.
//! It writes a new luma plane; chroma's left as it is.

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::kernels::{Function, Module, YuvPicture, arg};
use crate::{Copy2d, Cuda, DeviceBuffer, DevicePtr, Mem, Stream};

const HEADER: &str = include_str!("../kernels/deblur_nn.h");

/// A number the weights' header defines.
fn defined(name: &str) -> usize {
    HEADER
        .lines()
        .find_map(|l| l.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok())
        .unwrap_or_else(|| panic!("deblur_nn.h defines {name}"))
}

#[repr(C)]
struct DeblurArgs {
    y0: u64,
    y1: u64,
    y2: u64,
    pitch0: i32,
    pitch1: i32,
    pitch2: i32,
    width: i32,
    height: i32,
    w2: i32,
    h2: i32,
    bytes: i32,
    maxcode: i32,
    shift: i32,
    full: i32,
    strength: f32,
    pitch_out: i32,
    input: u64,
    a: u64,
    b: u64,
    d: u64,
    out: u64,
}

/// How this frame follows the one before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// The next frame.
    Next,
    /// The same frame again (paused, and the settings changed).
    Same,
    /// Not the next: after a seek, say. The frames before it aren't known.
    Restart,
}

/// The memory a picture's size needs: the frames before (their luma), the layers' channels,
/// and the luma written.
pub struct DeblurBuffers {
    width: u32,
    height: u32,
    bytes: u32,
    history: [(DeviceBuffer, usize); 3],
    newest: usize,
    /// Frames in `history` that are this run's (0 to 3).
    held: usize,
    input: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    d: DeviceBuffer,
    out: DeviceBuffer,
    pitch: usize,
}

impl DeblurBuffers {
    pub fn new(cuda: &'static Cuda, width: u32, height: u32, bytes: u32) -> Result<Self> {
        let half = width.div_ceil(2) as usize * height.div_ceil(2) as usize;
        let row = (width * bytes) as usize;
        let history = [
            DeviceBuffer::rows(cuda, row, height as usize)?,
            DeviceBuffer::rows(cuda, row, height as usize)?,
            DeviceBuffer::rows(cuda, row, height as usize)?,
        ];
        let channels = half * defined("DEBLUR_WIDTH") * 2;
        let (out, pitch) = DeviceBuffer::rows(cuda, row, height as usize)?;
        Ok(Self {
            width,
            height,
            bytes,
            history,
            newest: 0,
            held: 0,
            input: DeviceBuffer::new(cuda, half * 16 * 2)?,
            a: DeviceBuffer::new(cuda, channels)?,
            b: DeviceBuffer::new(cuda, channels)?,
            d: DeviceBuffer::new(cuda, half * 8 * 4)?,
            out,
            pitch,
        })
    }

    /// Made for pictures like this.
    pub fn fits(&self, yuv: &YuvPicture) -> bool {
        (self.width, self.height, self.bytes) == (yuv.width, yuv.height, yuv.bytes)
    }

    /// GPU memory in use.
    pub fn len(&self) -> usize {
        self.history.iter().map(|(b, _)| b.len()).sum::<usize>()
            + self.input.len()
            + self.a.len()
            + self.b.len()
            + self.d.len()
            + self.out.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The frame `back` before the newest (0 is the newest), or the oldest there is.
    fn frame(&self, back: usize) -> (DevicePtr, usize) {
        let back = back.min(self.held.max(1) - 1);
        let (b, pitch) = &self.history[(self.newest + 3 - back) % 3];
        (b.ptr(), *pitch)
    }
}

pub struct Deblur {
    pack: Function,
    first: Function,
    mids: Vec<Function>,
    last: Function,
    out: Function,
    _module: Module,
}

impl Deblur {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Deblur> {
        static D: OnceLock<Result<Deblur, String>> = OnceLock::new();
        D.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/deblur.ptx"), "the motion deblur kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self {
            pack: m.function("deblur_pack")?,
            first: m.function("deblur_first")?,
            mids: (0..defined("DEBLUR_MID_COUNT"))
                .map(|i| m.function(&format!("deblur_m{i}")))
                .collect::<Result<_>>()?,
            last: m.function("deblur_last")?,
            out: m.function("deblur_out")?,
            _module: m,
        })
    }

    /// `yuv`'s luma with `strength` (0 to 1) of the network's change, written to `bufs`
    /// (which keep this frame's luma for the ones after); returns where, and its pitch.
    ///
    /// # Safety
    /// `yuv`'s planes must stay valid until the stream's past this, and `bufs` until it's
    /// past whatever reads the plane returned.
    pub unsafe fn apply(
        &self,
        stream: &Stream,
        yuv: &YuvPicture,
        bufs: &mut DeblurBuffers,
        strength: f32,
        step: Step,
    ) -> Result<(DevicePtr, usize)> {
        anyhow::ensure!(bufs.fits(yuv), "the motion deblur's buffers are for another size");
        let (w, h) = (yuv.width, yuv.height);
        if step != Step::Same || bufs.held == 0 {
            if step == Step::Next && bufs.held > 0 {
                bufs.newest = (bufs.newest + 1) % 3;
                bufs.held = (bufs.held + 1).min(3);
            } else {
                bufs.held = 1;
            }
            let (dst, pitch) = &bufs.history[bufs.newest];
            // SAFETY: the plane's the caller's, valid; ours is of its size.
            unsafe {
                Copy2d {
                    src: Mem::Device { ptr: yuv.planes[0], pitch: yuv.pitches[0] },
                    dst: dst.mem(*pitch),
                    row_bytes: (w * yuv.bytes) as usize,
                    rows: h as usize,
                }
                .enqueue(stream)?;
            }
        }
        let ((y0, p0), (y1, p1)) = (bufs.frame(2), bufs.frame(1));
        let container = yuv.bytes * 8;
        let mut a = DeblurArgs {
            y0,
            y1,
            y2: yuv.planes[0],
            pitch0: p0 as i32,
            pitch1: p1 as i32,
            pitch2: yuv.pitches[0] as i32,
            width: w as i32,
            height: h as i32,
            w2: w.div_ceil(2) as i32,
            h2: h.div_ceil(2) as i32,
            bytes: yuv.bytes as i32,
            maxcode: ((1u32 << yuv.bits) - 1) as i32,
            shift: if yuv.msb_aligned { (container - yuv.bits) as i32 } else { 0 },
            full: i32::from(yuv.full_range),
            strength,
            pitch_out: bufs.pitch as i32,
            input: bufs.input.ptr(),
            a: bufs.a.ptr(),
            b: bufs.b.ptr(),
            d: bufs.d.ptr(),
            out: bufs.out.ptr(),
        };
        let mut args = [arg(&mut a)];
        let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
        let grid = (w2.div_ceil(16), h2.div_ceil(16));
        // SAFETY: the arguments match the kernels'; the caller vouches for its memory. The
        // packing and the output are a thread a pixel; the layers, on the tensor cores,
        // 128 threads a 16x16 block of the half-size grid.
        unsafe {
            self.pack.launch_2d(stream, w2, h2, &mut args)?;
            for l in std::iter::once(&self.first).chain(&self.mids).chain([&self.last]) {
                l.launch(stream, grid, (128, 1), &mut args)?;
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
        assert_eq!(std::mem::size_of::<DeblurArgs>(), 3 * 8 + 13 * 4 + 4 + 5 * 8);
    }

    #[test]
    fn header_has_the_layers() {
        assert!(defined("DEBLUR_WIDTH").is_multiple_of(8));
        assert!(defined("DEBLUR_MID_COUNT") > 0);
    }
}
