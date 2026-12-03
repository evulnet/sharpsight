//! Sharpsight's own kernels (kernels/*.cu, compiled to PTX by scripts/build-kernels.ps1),
//! and the host side of them: working out what they're given.

use std::ffi::{CString, c_uint, c_void};
use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::{Cuda, DevicePtr, Stream};

/// A module of kernels, loaded from PTX.
pub struct Module {
    cuda: &'static Cuda,
    raw: *mut c_void,
}

// SAFETY: a loaded module may be used from any thread.
unsafe impl Send for Module {}
unsafe impl Sync for Module {}

impl Module {
    pub fn load(cuda: &'static Cuda, ptx: &str, name: &str) -> Result<Self> {
        cuda.enter()?;
        let text = CString::new(ptx)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: NUL-terminated PTX; the driver compiles it for this GPU.
        cuda.check(unsafe { (cuda.fns.module_load_data)(&mut raw, text.as_ptr().cast()) }, &format!("loading {name}"))?;
        Ok(Self { cuda, raw })
    }

    pub fn function(&self, name: &str) -> Result<Function> {
        let n = CString::new(name)?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: our module; an out-parameter.
        self.cuda.check(unsafe { (self.cuda.fns.module_get_function)(&mut raw, self.raw, n.as_ptr()) }, name)?;
        Ok(Function { cuda: self.cuda, raw, name: name.to_string() })
    }
}

/// A kernel.
pub struct Function {
    cuda: &'static Cuda,
    raw: *mut c_void,
    name: String,
}

// SAFETY: as for modules.
unsafe impl Send for Function {}
unsafe impl Sync for Function {}

impl Function {
    /// Runs it over a `width` x `height` grid of threads, 16 x 16 to a block.
    ///
    /// # Safety
    /// `args` must point to values of exactly the kernel's parameter types, in order, and
    /// whatever memory they refer to must be valid for the kernel's use.
    pub unsafe fn launch_2d(&self, stream: &Stream, width: u32, height: u32, args: &mut [*mut c_void]) -> Result<()> {
        let (bx, by) = (16, 16);
        let result = unsafe {
            (self.cuda.fns.launch_kernel)(
                self.raw,
                width.div_ceil(bx) as c_uint,
                height.div_ceil(by) as c_uint,
                1,
                bx,
                by,
                1,
                0,
                stream.raw(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.cuda.check(result, &format!("running {}", self.name))
    }
}

/// A pointer to a kernel argument.
pub fn arg<T>(value: &mut T) -> *mut c_void {
    (value as *mut T).cast()
}

/// How a YUV picture's numbers become colours: its matrix (ITU-T H.273's
/// `MatrixCoefficients`, as FFmpeg reports them).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YuvMatrix {
    /// RGB stored as G, B, R planes (H.273's 0).
    Gbr,
    Bt709,
    Fcc,
    /// BT.470 BG and SMPTE 170M (both "BT.601").
    Bt601,
    Smpte240,
    YCgCo,
    /// BT.2020 (constant luminance is treated as non-constant; it's almost never used).
    Bt2020,
}

impl YuvMatrix {
    /// H.273's code point, or None for "unspecified" and the ones not handled (then guess
    /// with [`guess`](Self::guess)).
    pub fn from_h273(code: u8) -> Option<Self> {
        Some(match code {
            0 => Self::Gbr,
            1 => Self::Bt709,
            4 => Self::Fcc,
            5 | 6 => Self::Bt601,
            7 => Self::Smpte240,
            8 => Self::YCgCo,
            9 | 10 => Self::Bt2020,
            _ => return None,
        })
    }

    /// What players assume when a video doesn't say: BT.601 for standard definition, 709 for
    /// HD, 2020 for UHD with BT.2020 primaries.
    pub fn guess(width: u32, height: u32, bt2020_primaries: bool) -> Self {
        if bt2020_primaries {
            Self::Bt2020
        } else if width >= 1280 || height > 576 {
            Self::Bt709
        } else {
            Self::Bt601
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Gbr => "RGB",
            Self::Bt709 => "BT.709",
            Self::Fcc => "FCC",
            Self::Bt601 => "BT.601",
            Self::Smpte240 => "SMPTE 240M",
            Self::YCgCo => "YCgCo",
            Self::Bt2020 => "BT.2020",
        }
    }

    /// Kr and Kb, for the matrices defined by them.
    fn kr_kb(self) -> Option<(f64, f64)> {
        match self {
            Self::Bt709 => Some((0.2126, 0.0722)),
            Self::Fcc => Some((0.30, 0.11)),
            Self::Bt601 => Some((0.299, 0.114)),
            Self::Smpte240 => Some((0.212, 0.087)),
            Self::Bt2020 => Some((0.2627, 0.0593)),
            Self::Gbr | Self::YCgCo => None,
        }
    }
}

/// Where chroma samples sit relative to luma (FFmpeg's `AVChromaLocation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaLocation {
    /// Horizontally on the left luma sample, vertically between (MPEG-2, H.264, HEVC's default).
    #[default]
    Left,
    Center,
    TopLeft,
    Top,
    BottomLeft,
    Bottom,
}

impl ChromaLocation {
    /// FFmpeg's number; unspecified (0) is the usual default, Left.
    pub fn from_ffmpeg(code: u8) -> Self {
        match code {
            2 => Self::Center,
            3 => Self::TopLeft,
            4 => Self::Top,
            5 => Self::BottomLeft,
            6 => Self::Bottom,
            _ => Self::Left,
        }
    }

    /// The offset of where the kernel samples chroma, in chroma samples, from centred.
    fn offsets(self, sx: u32, sy: u32) -> (f32, f32) {
        let h = match self {
            Self::Left | Self::TopLeft | Self::BottomLeft => 0.25,
            _ => 0.0,
        };
        let v = match self {
            Self::TopLeft | Self::Top => 0.25,
            Self::BottomLeft | Self::Bottom => -0.25,
            _ => 0.0,
        };
        (if sx > 0 { h } else { 0.0 }, if sy > 0 { v } else { 0.0 })
    }
}

/// A YUV picture in GPU memory, as the kernels take it.
#[derive(Debug, Clone, Copy)]
pub struct YuvPicture {
    /// Luma, then chroma: U and V planes, or one plane of UV pairs.
    pub planes: [DevicePtr; 3],
    pub pitches: [usize; 3],
    pub width: u32,
    pub height: u32,
    /// Bytes a sample: 1, or 2 for 9 to 16 bits.
    pub bytes: u32,
    /// The samples' depth, 8 to 16.
    pub bits: u32,
    /// High-depth samples are in the top bits (P010), not the bottom (yuv420p10).
    pub msb_aligned: bool,
    /// Chroma subsampling, as shifts: (1, 1) for 4:2:0, (1, 0) 4:2:2, (0, 0) 4:4:4.
    pub chroma_shift: (u32, u32),
    pub interleaved: bool,
    pub matrix: YuvMatrix,
    pub full_range: bool,
    pub chroma_location: ChromaLocation,
}

/// The kernels' `Yuv` (kernels/convert.cu): the same fields, in the same order.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct YuvArgs {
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
    scale: f32,
    hoff: f32,
    voff: f32,
    m: [f32; 9],
    off: [f32; 3],
}

/// `rgb = m * (code - off)`, where `code` is each sample's value from 0 to 1.
pub(crate) fn conversion(matrix: YuvMatrix, full_range: bool, bits: u32) -> ([f32; 9], [f32; 3]) {
    let max = ((1u64 << bits) - 1) as f64;
    let step = (1u64 << (bits - 8)) as f64;
    // Scale and offset taking code values to Y in 0..1 and chroma in -0.5..0.5.
    let (ys, yoff, cs, coff) = if full_range {
        (1.0, 0.0, 1.0, (1u64 << (bits - 1)) as f64 / max)
    } else {
        (max / (219.0 * step), 16.0 * step / max, max / (224.0 * step), 128.0 * step / max)
    };
    let conv: [f64; 9] = match (matrix, matrix.kr_kb()) {
        (_, Some((kr, kb))) => {
            let kg = 1.0 - kr - kb;
            [
                1.0,
                0.0,
                2.0 * (1.0 - kr),
                1.0,
                -2.0 * kb * (1.0 - kb) / kg,
                -2.0 * kr * (1.0 - kr) / kg,
                1.0,
                2.0 * (1.0 - kb),
                0.0,
            ]
        }
        // U is Cg, V is Co.
        (YuvMatrix::YCgCo, _) => [1.0, -1.0, 1.0, 1.0, 1.0, 0.0, 1.0, -1.0, -1.0],
        // Y is G, U is B, V is R; all three are full-scale, like luma.
        _ => {
            let m = [0.0, 0.0, ys, ys, 0.0, 0.0, 0.0, ys, 0.0];
            return (m.map(|v| v as f32), [yoff as f32; 3]);
        }
    };
    let scales = [ys, cs, cs];
    let mut m = [0f32; 9];
    for r in 0..3 {
        for c in 0..3 {
            m[r * 3 + c] = (conv[r * 3 + c] * scales[c]) as f32;
        }
    }
    (m, [yoff as f32, coff as f32, coff as f32])
}

impl YuvPicture {
    fn args(&self) -> YuvArgs {
        let (m, off) = conversion(self.matrix, self.full_range, self.bits);
        let container = if self.bytes == 1 { 8 } else { 16 };
        let shift = if self.msb_aligned { container - self.bits } else { 0 };
        let (sx, sy) = self.chroma_shift;
        let (hoff, voff) = self.chroma_location.offsets(sx, sy);
        YuvArgs {
            y: self.planes[0],
            u: self.planes[1],
            v: self.planes[2],
            pitch_y: self.pitches[0] as i32,
            pitch_c: self.pitches[1] as i32,
            width: self.width as i32,
            height: self.height as i32,
            bytes: self.bytes as i32,
            sx: sx as i32,
            sy: sy as i32,
            interleaved: i32::from(self.interleaved),
            scale: (1.0 / ((((1u64 << self.bits) - 1) << shift) as f64)) as f32,
            hoff,
            voff,
            m,
            off,
        }
    }
}

/// Sharpsight's kernels, loaded.
pub struct Kernels {
    yuv_to_rgba8: Function,
    yuv_to_rgba16: Function,
    yuv_to_rgba8_thumb: Function,
    _convert: Module,
}

impl Kernels {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Kernels> {
        static K: OnceLock<Result<Kernels, String>> = OnceLock::new();
        K.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let convert = Module::load(cuda, include_str!("../kernels/convert.ptx"), "the colour conversion kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self {
            yuv_to_rgba8: convert.function("yuv_to_rgba8")?,
            yuv_to_rgba16: convert.function("yuv_to_rgba16")?,
            yuv_to_rgba8_thumb: convert.function("yuv_to_rgba8_thumb")?,
            _convert: convert,
        })
    }

    /// Converts `src` to 8-bit RGBA at `out` (rows `out_pitch` bytes apart), dithering
    /// deeper sources. `frame` varies the dither from frame to frame.
    ///
    /// # Safety
    /// `src`'s planes and `out` (width x height x 4 bytes at its pitch) must stay valid
    /// until the stream gets past this.
    pub unsafe fn yuv_to_rgba8(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        out: DevicePtr,
        out_pitch: usize,
        frame: u32,
    ) -> Result<()> {
        let mut a = src.args();
        let (mut out, mut pitch) = (out, out_pitch as i32);
        let mut dither: f32 = if src.bits > 8 { 1.0 } else { 0.0 };
        let mut frame = frame;
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch), arg(&mut dither), arg(&mut frame)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgba8.launch_2d(stream, src.width, src.height, &mut args) }
    }

    /// Converts `src` to 16-bit RGBA at `out`.
    ///
    /// # Safety
    /// As for [`yuv_to_rgba8`](Self::yuv_to_rgba8), with 8 bytes a pixel.
    pub unsafe fn yuv_to_rgba16(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        out: DevicePtr,
        out_pitch: usize,
    ) -> Result<()> {
        let mut a = src.args();
        let (mut out, mut pitch) = (out, out_pitch as i32);
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgba16.launch_2d(stream, src.width, src.height, &mut args) }
    }

    /// A `width` x `height` 8-bit RGBA picture of `src`, for a thumbnail.
    ///
    /// # Safety
    /// As for [`yuv_to_rgba8`](Self::yuv_to_rgba8), for the thumbnail's size.
    pub unsafe fn thumbnail(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        out: DevicePtr,
        out_pitch: usize,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let mut a = src.args();
        let (mut out, mut pitch, mut w, mut h) = (out, out_pitch as i32, width as i32, height as i32);
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch), arg(&mut w), arg(&mut h)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgba8_thumb.launch_2d(stream, width, height, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(m: &[f32; 9], off: &[f32; 3], code: [f64; 3]) -> [f64; 3] {
        let c = [code[0] - off[0] as f64, code[1] - off[1] as f64, code[2] - off[2] as f64];
        [0, 1, 2].map(|r| (0..3).map(|i| m[r * 3 + i] as f64 * c[i]).sum())
    }

    fn close(a: [f64; 3], b: [f64; 3]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 2e-3)
    }

    #[test]
    fn limited_range_black_and_white() {
        let (m, off) = conversion(YuvMatrix::Bt709, false, 8);
        assert!(close(apply(&m, &off, [16.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0]), [0.0; 3]));
        assert!(close(apply(&m, &off, [235.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0]), [1.0; 3]));
        // 10 bits: 64 and 940.
        let (m, off) = conversion(YuvMatrix::Bt2020, false, 10);
        assert!(close(apply(&m, &off, [64.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0]), [0.0; 3]));
        assert!(close(apply(&m, &off, [940.0 / 1023.0, 512.0 / 1023.0, 512.0 / 1023.0]), [1.0; 3]));
    }

    #[test]
    fn bt709_primaries() {
        // Red in limited-range BT.709 8-bit is (63, 102, 240); 75% red is (51, 109, 212).
        let (m, off) = conversion(YuvMatrix::Bt709, false, 8);
        let rgb = apply(&m, &off, [63.0 / 255.0, 102.0 / 255.0, 240.0 / 255.0]);
        assert!(rgb.iter().zip([1.0, 0.0, 0.0]).all(|(a, b)| (a - b).abs() < 4e-3), "{rgb:?}");
        let rgb = apply(&m, &off, [51.0 / 255.0, 109.0 / 255.0, 212.0 / 255.0]);
        assert!(rgb.iter().zip([0.75, 0.0, 0.0]).all(|(a, b)| (a - b).abs() < 4e-3), "{rgb:?}");
    }

    #[test]
    fn bt601_full_range_grey() {
        let (m, off) = conversion(YuvMatrix::Bt601, true, 8);
        assert!(close(apply(&m, &off, [0.5, 128.0 / 255.0, 128.0 / 255.0]), [0.5; 3]));
    }

    #[test]
    fn gbr_reorders_planes() {
        let (m, off) = conversion(YuvMatrix::Gbr, true, 8);
        // Planes are G, B, R.
        assert!(close(apply(&m, &off, [0.2, 0.3, 0.9]), [0.9, 0.2, 0.3]));
    }

    #[test]
    fn ycgco_grey() {
        let (m, off) = conversion(YuvMatrix::YCgCo, true, 8);
        assert!(close(apply(&m, &off, [0.4, 128.0 / 255.0, 128.0 / 255.0]), [0.4; 3]));
    }

    #[test]
    fn chroma_siting() {
        assert_eq!(ChromaLocation::Left.offsets(1, 1), (0.25, 0.0));
        assert_eq!(ChromaLocation::TopLeft.offsets(1, 1), (0.25, 0.25));
        assert_eq!(ChromaLocation::Center.offsets(0, 0), (0.0, 0.0));
    }

    #[test]
    fn kernel_args_layout() {
        // Must match the CUDA struct: 3 pointers, 8 ints, then 15 floats (padded to 8 bytes).
        assert_eq!(std::mem::size_of::<YuvArgs>(), 120);
    }

    #[test]
    fn guesses() {
        assert_eq!(YuvMatrix::guess(720, 480, false), YuvMatrix::Bt601);
        assert_eq!(YuvMatrix::guess(1920, 1080, false), YuvMatrix::Bt709);
        assert_eq!(YuvMatrix::guess(3840, 2160, true), YuvMatrix::Bt2020);
    }
}
