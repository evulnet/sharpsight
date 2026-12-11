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
        // SAFETY: as the caller vouches.
        unsafe { self.launch(stream, (width.div_ceil(16), height.div_ceil(16)), (16, 16), args) }
    }

    /// Runs it as a `grid` of blocks of `block` threads.
    ///
    /// # Safety
    /// As for [`launch_2d`](Self::launch_2d).
    pub unsafe fn launch(
        &self,
        stream: &Stream,
        grid: (u32, u32),
        block: (u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let result = unsafe {
            (self.cuda.fns.launch_kernel)(
                self.raw,
                grid.0 as c_uint,
                grid.1 as c_uint,
                1,
                block.0 as c_uint,
                block.1 as c_uint,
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

/// The colours a picture's RGB means: ITU-T H.273's `ColourPrimaries`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Primaries {
    Bt709,
    /// NTSC 1953 (H.273's 4); its white point (illuminant C) is taken as D65.
    Bt470M,
    /// PAL and SECAM (625-line "BT.601").
    Bt470Bg,
    /// NTSC and SMPTE C (525-line "BT.601"); SMPTE 240M has the same.
    Smpte170M,
    Bt2020,
    /// Display P3 (H.273's 12).
    DisplayP3,
}

impl Primaries {
    /// H.273's code point, or None for unspecified and the ones not handled (then
    /// [`guess`](Self::guess)).
    pub fn from_h273(code: u8) -> Option<Self> {
        Some(match code {
            1 => Self::Bt709,
            4 => Self::Bt470M,
            5 => Self::Bt470Bg,
            6 | 7 => Self::Smpte170M,
            9 => Self::Bt2020,
            12 => Self::DisplayP3,
            _ => return None,
        })
    }

    /// What a video that doesn't say probably has: from its height, as for the matrix.
    pub fn guess(width: u32, height: u32) -> Self {
        if width >= 1280 || height > 576 {
            Self::Bt709
        } else if height > 486 {
            Self::Bt470Bg
        } else {
            Self::Smpte170M
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Bt709 => "BT.709",
            Self::Bt470M => "BT.470 M",
            Self::Bt470Bg => "BT.601 (625)",
            Self::Smpte170M => "BT.601 (525)",
            Self::Bt2020 => "BT.2020",
            Self::DisplayP3 => "Display P3",
        }
    }

    /// Red, green and blue, as CIE 1931 x, y.
    fn xy(self) -> [[f64; 2]; 3] {
        match self {
            Self::Bt709 => [[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]],
            Self::Bt470M => [[0.67, 0.33], [0.21, 0.71], [0.14, 0.08]],
            Self::Bt470Bg => [[0.64, 0.33], [0.29, 0.60], [0.15, 0.06]],
            Self::Smpte170M => [[0.630, 0.340], [0.310, 0.595], [0.155, 0.070]],
            Self::Bt2020 => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
            Self::DisplayP3 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
        }
    }

    /// Linear RGB to CIE XYZ, white (D65) at Y = 1.
    fn to_xyz(self) -> [[f64; 3]; 3] {
        let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
        let p = self.xy().map(xyz);
        let cols = [[p[0][0], p[1][0], p[2][0]], [p[0][1], p[1][1], p[2][1]], [p[0][2], p[1][2], p[2][2]]];
        let w = xyz([0.3127, 0.3290]);
        let s = mul_vec(&invert(&cols), w);
        cols.map(|row| [row[0] * s[0], row[1] * s[1], row[2] * s[2]])
    }

    /// The linear-light matrix taking this gamut's RGB to `to`'s.
    pub fn conversion_to(self, to: Primaries) -> [[f64; 3]; 3] {
        mul(&invert(&to.to_xyz()), &self.to_xyz())
    }
}

fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn mul_vec(a: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| (0..3).map(|k| a[r][k] * v[k]).sum())
}

fn invert(m: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

/// How a picture's RGB numbers become light: ITU-T H.273's `TransferCharacteristics`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transfer {
    /// SDR video (BT.709, 601, 2020 at 10 and 12 bits), shown with BT.1886's gamma 2.4.
    Gamma,
    Srgb,
    /// SMPTE ST 2084 (HDR10, Dolby Vision).
    Pq,
    /// ARIB STD-B67 (broadcast HDR).
    Hlg,
    Linear,
}

impl Transfer {
    /// H.273's code point; unspecified and unknown ones are SDR video's.
    pub fn from_h273(code: u8) -> Self {
        match code {
            8 => Self::Linear,
            13 => Self::Srgb,
            16 => Self::Pq,
            18 => Self::Hlg,
            _ => Self::Gamma,
        }
    }

    pub fn is_hdr(self) -> bool {
        matches!(self, Self::Pq | Self::Hlg)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Gamma => "SDR",
            Self::Srgb => "sRGB",
            Self::Pq => "PQ",
            Self::Hlg => "HLG",
            Self::Linear => "linear",
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::Gamma => 1,
            Self::Pq => 2,
            Self::Hlg => 3,
            Self::Srgb => 4,
            Self::Linear => 5,
        }
    }
}

/// What the converted picture is for: the display's colours.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Target {
    pub primaries: Primaries,
    /// SDR displays: None keeps the source's own SDR transfer (shows it as it was
    /// mastered to be seen); HDR sources are encoded with gamma 2.4 for them.
    /// HDR displays: PQ, or linear (scRGB, 1.0 = 80 nits).
    pub transfer: Option<Transfer>,
    /// The brightest the display shows, nits: HDR above it is tone mapped.
    pub peak: f32,
    /// SDR white, nits: where SDR content and HDR's diffuse white sit.
    pub sdr_white: f32,
    /// Tone map HDR above `peak` (off clips it).
    pub tone_map: bool,
    /// How far subsampled chroma follows luma's edges, 0 (plain Catmull-Rom) to 1.
    pub chroma_from_luma: f32,
    /// Debanding strength, 0 (off) to 1.
    pub deband: f32,
}

impl Target {
    /// An ordinary SDR monitor: BT.709, with HDR brought down to SDR white (203 nits, as
    /// BT.2408 puts HDR's diffuse white).
    pub const SDR: Target = Target {
        primaries: Primaries::Bt709,
        transfer: None,
        peak: 203.0,
        sdr_white: 203.0,
        tone_map: true,
        chroma_from_luma: 0.0,
        deband: 0.0,
    };
}

/// A picture's colours: what its RGB means.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Colours {
    pub primaries: Primaries,
    pub transfer: Transfer,
    /// For HDR, the brightest it's meant to get, nits (from its mastering metadata).
    pub peak: f32,
}

impl Default for Colours {
    fn default() -> Self {
        Self { primaries: Primaries::Bt709, transfer: Transfer::Gamma, peak: 100.0 }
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
    pub colours: Colours,
    /// For chroma from luma: where [`Kernels::luma_proxy`] put its floats (0: none).
    pub proxy: DevicePtr,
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
    manage: i32,
    in_tf: i32,
    out_tf: i32,
    tonemap: i32,
    g: [f32; 9],
    sdr_white: f32,
    src_peak: f32,
    dst_peak: f32,
    hlg_peak: f32,
    out_scale: f32,
    cfl: f32,
    deband: f32,
    deband_range: i32,
    seed: u32,
    /// What C puts here to align `proxy`, made explicit so the struct has no padding.
    _pad: u32,
    proxy: u64,
}

/// The kernels' colour stage, for `colours` shown on `target`: None when there's nothing
/// to do (the same gamut and an SDR transfer kept as it is).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColourStage {
    pub in_tf: Transfer,
    pub out_tf: Transfer,
    pub gamut: [[f64; 3]; 3],
    pub tone_map: Option<(f32, f32)>,
    pub sdr_white: f32,
    pub hlg_peak: f32,
    pub out_scale: f32,
}

impl ColourStage {
    pub fn plan(colours: &Colours, target: &Target) -> Option<Self> {
        let out_tf = match (target.transfer, colours.transfer) {
            (Some(t), _) => t,
            (None, Transfer::Pq | Transfer::Hlg | Transfer::Linear) => Transfer::Gamma,
            (None, t) => t,
        };
        // HLG is shown as BT.2100 has it for a 1000-nit display, unless the display's dimmer.
        let hlg_peak = target.peak.clamp(target.sdr_white, 1000.0);
        let src_peak = match colours.transfer {
            Transfer::Pq => colours.peak,
            Transfer::Hlg => hlg_peak,
            _ => target.sdr_white,
        };
        let tone_map = (target.tone_map && colours.transfer.is_hdr() && src_peak > target.peak * 1.01)
            .then_some((src_peak, target.peak));
        if colours.transfer == out_tf && colours.primaries == target.primaries && tone_map.is_none() {
            return None;
        }
        Some(Self {
            in_tf: colours.transfer,
            out_tf,
            gamut: colours.primaries.conversion_to(target.primaries),
            tone_map,
            sdr_white: target.sdr_white,
            hlg_peak,
            // scRGB's 1.0 is 80 nits.
            out_scale: if out_tf == Transfer::Linear && target.transfer.is_some() {
                target.sdr_white / 80.0
            } else {
                1.0
            },
        })
    }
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
    fn args(&self, target: &Target) -> YuvArgs {
        let stage = ColourStage::plan(&self.colours, target);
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
            manage: i32::from(stage.is_some()),
            in_tf: stage.map_or(0, |s| s.in_tf.code()),
            out_tf: stage.map_or(0, |s| s.out_tf.code()),
            tonemap: i32::from(stage.is_some_and(|s| s.tone_map.is_some())),
            g: stage.map_or([0.0; 9], |s| std::array::from_fn(|i| s.gamut[i / 3][i % 3] as f32)),
            sdr_white: target.sdr_white,
            src_peak: stage.and_then(|s| s.tone_map).map_or(0.0, |t| t.0),
            dst_peak: stage.and_then(|s| s.tone_map).map_or(0.0, |t| t.1),
            hlg_peak: stage.map_or(1000.0, |s| s.hlg_peak),
            out_scale: stage.map_or(1.0, |s| s.out_scale),
            cfl: target.chroma_from_luma.clamp(0.0, 1.0),
            deband: deband_threshold(target.deband),
            deband_range: deband_range(self.height),
            seed: 0,
            _pad: 0,
            proxy: self.proxy,
        }
    }
}

/// The bytes of the kernels' `Yuv` struct.
pub const YUV_ARGS_BYTES: usize = std::mem::size_of::<YuvArgs>();

impl YuvPicture {
    /// The kernels' `Yuv` for this picture shown on `target`, as bytes, with `seed` for
    /// debanding's pattern: for other GPU code with the same struct (the Metal port of
    /// convert.cu), `planes` and `proxy` holding its own addresses.
    pub fn args_bytes(&self, target: &Target, seed: u32) -> [u8; YUV_ARGS_BYTES] {
        let a = YuvArgs { seed, ..self.args(target) };
        // SAFETY: YuvArgs is plain old data, repr(C), exactly this size, with no padding.
        unsafe { std::mem::transmute::<YuvArgs, [u8; YUV_ARGS_BYTES]>(a) }
    }
}

/// The difference (0 to 1 of the range) under which debanding takes neighbours to be one
/// gradient, for a strength of 0 to 1: from one 8-bit step and a bit (the bands themselves)
/// to four, which smooths soft texture too.
fn deband_threshold(strength: f32) -> f32 {
    if strength <= 0.0 { 0.0 } else { (1.2 + 2.8 * strength.min(1.0)) / 255.0 }
}

/// How far away debanding looks, pixels: bands are wide, and wider in bigger pictures.
fn deband_range(height: u32) -> i32 {
    ((16.0 * height as f32 / 1080.0).round() as i32).clamp(6, 32)
}

/// The blocks [`Kernels::measure_pq`] measures, across and down.
pub fn measure_blocks(width: u32, height: u32) -> (u32, u32) {
    (width.div_ceil(8), height.div_ceil(8))
}

/// A PQ signal's brightness, nits.
pub fn pq_nits(e: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.84375;
    const C1: f32 = 0.8359375;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.6875;
    let p = e.max(0.0).powf(1.0 / M2);
    ((p - C1).max(0.0) / (C2 - C3 * p)).powf(1.0 / M1) * 10000.0
}

/// Nits as a PQ signal.
pub fn nits_pq(nits: f32) -> f32 {
    const M1: f32 = 0.159_301_76;
    const M2: f32 = 78.84375;
    const C1: f32 = 0.8359375;
    const C2: f32 = 18.851_563;
    const C3: f32 = 18.6875;
    let p = (nits / 10000.0).max(0.0).powf(M1);
    ((C1 + C2 * p) / (1.0 + C3 * p)).powf(M2)
}

/// Sharpsight's kernels, loaded.
pub struct Kernels {
    yuv_to_rgba8: Function,
    yuv_to_rgbaf16: Function,
    yuv_to_rgb10a2: Function,
    yuv_to_rgba8_thumb: Function,
    measure_pq: Function,
    luma_proxy: Function,
    detail_residual: Function,
    detail_add: Function,
    rgb_to_yuv420: Function,
    _convert: Module,
    _detail: Module,
    _encode: Module,
}

/// What the display adds to a picture, for [`Kernels::rgb_to_yuv420`] to add too.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Look {
    /// Contrast-adaptive sharpening, 0 to 1.
    pub sharpen: f32,
    /// Film grain, 0 to 1.
    pub grain: f32,
    /// A number for the video frame (the grain changes with it).
    pub seed: u32,
}

/// Where [`Kernels::rgb_to_yuv420`] writes: NV12 (or P010) planes.
#[derive(Debug, Clone, Copy)]
pub struct Yuv420 {
    pub y: DevicePtr,
    pub y_pitch: usize,
    pub uv: DevicePtr,
    pub uv_pitch: usize,
    /// P010 (16-bit samples), else NV12.
    pub ten_bit: bool,
}

/// A packed RGB picture on the GPU, as [`Kernels::recover_detail`] takes it.
#[derive(Debug, Clone, Copy)]
pub struct Packed {
    pub ptr: DevicePtr,
    pub pitch: usize,
    pub width: u32,
    pub height: u32,
    /// 10 bits a colour (R in the low bits, then G, B and 2 of alpha), not 8 (RGBA).
    pub ten_bit: bool,
}

impl Kernels {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Kernels> {
        static K: OnceLock<Result<Kernels, String>> = OnceLock::new();
        K.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let convert = Module::load(cuda, include_str!("../kernels/convert.ptx"), "the colour conversion kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        let detail = Module::load(cuda, include_str!("../kernels/detail.ptx"), "the detail recovery kernels")?;
        let encode = Module::load(cuda, include_str!("../kernels/encode.ptx"), "the export kernels")?;
        Ok(Self {
            yuv_to_rgba8: convert.function("yuv_to_rgba8")?,
            yuv_to_rgbaf16: convert.function("yuv_to_rgbaf16")?,
            yuv_to_rgb10a2: convert.function("yuv_to_rgb10a2")?,
            yuv_to_rgba8_thumb: convert.function("yuv_to_rgba8_thumb")?,
            measure_pq: convert.function("measure_pq")?,
            luma_proxy: convert.function("luma_proxy")?,
            detail_residual: detail.function("detail_residual")?,
            detail_add: detail.function("detail_add")?,
            rgb_to_yuv420: encode.function("rgb_to_yuv420")?,
            _convert: convert,
            _detail: detail,
            _encode: encode,
        })
    }

    /// Converts `src` to 8-bit RGBA for `target` at `out` (rows `out_pitch` bytes apart),
    /// dithering deeper sources. `frame` varies the dither from frame to frame.
    ///
    /// # Safety
    /// `src`'s planes and `out` (width x height x 4 bytes at its pitch) must stay valid
    /// until the stream gets past this.
    pub unsafe fn yuv_to_rgba8(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        target: &Target,
        out: DevicePtr,
        out_pitch: usize,
        frame: u32,
    ) -> Result<()> {
        let mut a = src.args(target);
        let (mut out, mut pitch) = (out, out_pitch as i32);
        // Deep sources, colours that had to be worked on and debanded gradients land
        // between 8-bit steps.
        let mut dither: f32 = if src.bits > 8 || a.manage != 0 || a.deband > 0.0 { 1.0 } else { 0.0 };
        let mut frame = frame;
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch), arg(&mut dither), arg(&mut frame)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgba8.launch_2d(stream, src.width, src.height, &mut args) }
    }

    /// Converts `src` to packed 10-bit RGB (R in the low bits) for `target` at `out`,
    /// dithering deeper sources and colours worked on.
    ///
    /// # Safety
    /// As for [`yuv_to_rgba8`](Self::yuv_to_rgba8).
    pub unsafe fn yuv_to_rgb10a2(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        target: &Target,
        out: DevicePtr,
        out_pitch: usize,
        frame: u32,
    ) -> Result<()> {
        let mut a = src.args(target);
        let (mut out, mut pitch) = (out, out_pitch as i32);
        let mut dither: f32 = if src.bits > 10 || a.manage != 0 || a.deband > 0.0 { 1.0 } else { 0.0 };
        let mut frame = frame;
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch), arg(&mut dither), arg(&mut frame)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgb10a2.launch_2d(stream, src.width, src.height, &mut args) }
    }

    /// Converts `src` to half-float RGBA for `target` at `out`.
    ///
    /// # Safety
    /// As for [`yuv_to_rgba8`](Self::yuv_to_rgba8), with 8 bytes a pixel.
    pub unsafe fn yuv_to_rgbaf16(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        target: &Target,
        out: DevicePtr,
        out_pitch: usize,
    ) -> Result<()> {
        let mut a = src.args(target);
        let (mut out, mut pitch) = (out, out_pitch as i32);
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgbaf16.launch_2d(stream, src.width, src.height, &mut args) }
    }

    /// The bytes [`luma_proxy`](Self::luma_proxy) writes for `src`: a float for each chroma
    /// sample.
    pub fn proxy_bytes(src: &YuvPicture) -> usize {
        let (sx, sy) = src.chroma_shift;
        (src.width.div_ceil(1 << sx) * src.height.div_ceil(1 << sy)) as usize * 4
    }

    /// Bytes a residual for [`recover_detail`](Self::recover_detail) takes a row, for a
    /// `width`-pixel video (half-float RGBA).
    pub fn residual_row_bytes(width: u32) -> usize {
        width as usize * 8
    }

    /// Adds back to `big` (VSR's picture, in place) `amount` (0 to 1) of what VSR took from
    /// `src` (the picture VSR was given, in the same packing): `src` less `big` averaged down
    /// to `src`'s size, upscaled. `residual` is scratch, `src`'s size, rows
    /// [`residual_row_bytes`](Self::residual_row_bytes) or more apart (`residual_pitch`).
    ///
    /// # Safety
    /// The pictures and `residual` must be the sizes given and stay valid until the stream
    /// gets past this.
    pub unsafe fn recover_detail(
        &self,
        stream: &Stream,
        src: &Packed,
        big: &Packed,
        residual: DevicePtr,
        residual_pitch: usize,
        amount: f32,
    ) -> Result<()> {
        if src.ten_bit != big.ten_bit {
            anyhow::bail!("recovering detail between pictures packed differently");
        }
        let mut format = big.ten_bit as i32;
        let (mut sp, mut sp_pitch, mut sw, mut sh) = (src.ptr, src.pitch as i32, src.width as i32, src.height as i32);
        let (mut bp, mut bp_pitch, mut bw, mut bh) = (big.ptr, big.pitch as i32, big.width as i32, big.height as i32);
        let (mut rp, mut rp_pitch, mut amount) = (residual, residual_pitch as i32, amount);
        let mut a = [
            arg(&mut sp),
            arg(&mut sp_pitch),
            arg(&mut sw),
            arg(&mut sh),
            arg(&mut bp),
            arg(&mut bp_pitch),
            arg(&mut bw),
            arg(&mut bh),
            arg(&mut format),
            arg(&mut rp),
            arg(&mut rp_pitch),
        ];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.detail_residual.launch_2d(stream, src.width, src.height, &mut a)? };
        let mut b = [
            arg(&mut bp),
            arg(&mut bp_pitch),
            arg(&mut bw),
            arg(&mut bh),
            arg(&mut format),
            arg(&mut rp),
            arg(&mut rp_pitch),
            arg(&mut sw),
            arg(&mut sh),
            arg(&mut amount),
        ];
        // SAFETY: as above.
        unsafe { self.detail_add.launch_2d(stream, big.width, big.height, &mut b) }
    }

    /// Makes a packed RGB picture (`format` 0: RGBA, 1: 10-bit, R in the low bits; 2: half
    /// floats) `width` x `height` ready for the encoder: `look` added, then YUV 4:2:0,
    /// limited range, BT.709 (BT.2020 with `hdr`), into `out`. `dither`: 8-bit output
    /// dithered (for deeper pictures, or a look).
    ///
    /// # Safety
    /// `src` and `out`'s planes must be those sizes, and stay valid until the stream gets
    /// past this.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rgb_to_yuv420(
        &self,
        stream: &Stream,
        src: DevicePtr,
        src_pitch: usize,
        width: u32,
        height: u32,
        format: i32,
        look: Look,
        hdr: bool,
        dither: bool,
        out: &Yuv420,
    ) -> Result<()> {
        let (mut sp, mut spitch, mut w, mut h, mut f, mut look) =
            (src, src_pitch as i32, width as i32, height as i32, format, look);
        let (mut hdr, mut ten, mut dither) = (hdr as i32, out.ten_bit as i32, dither as i32);
        let (mut y, mut yp, mut uv, mut uvp) = (out.y, out.y_pitch as i32, out.uv, out.uv_pitch as i32);
        let mut a = [
            arg(&mut sp),
            arg(&mut spitch),
            arg(&mut w),
            arg(&mut h),
            arg(&mut f),
            arg(&mut look),
            arg(&mut hdr),
            arg(&mut ten),
            arg(&mut dither),
            arg(&mut y),
            arg(&mut yp),
            arg(&mut uv),
            arg(&mut uvp),
        ];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.rgb_to_yuv420.launch_2d(stream, width.div_ceil(2), height.div_ceil(2), &mut a) }
    }

    /// Works out, into `out`, the luma where each of `src`'s chroma samples sits, for
    /// chroma from luma to read (set [`YuvPicture::proxy`] to it).
    ///
    /// # Safety
    /// `src`'s planes, and `out` ([`proxy_bytes`](Self::proxy_bytes) or more), must stay
    /// valid until the stream gets past this.
    pub unsafe fn luma_proxy(&self, stream: &Stream, src: &YuvPicture, out: DevicePtr) -> Result<()> {
        let mut a = src.args(&Target::SDR);
        let mut out = out;
        let (sx, sy) = src.chroma_shift;
        let mut args = [arg(&mut a), arg(&mut out)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.luma_proxy.launch_2d(stream, src.width.div_ceil(1 << sx), src.height.div_ceil(1 << sy), &mut args) }
    }

    /// Measures how bright `src` (PQ) is into `out`: two 32-bit floats, the largest 8x8
    /// block's mean of max(R, G, B) as a PQ signal, and the sum of all the blocks' (divide
    /// by [`measure_blocks`]). Zeroes `out` first.
    ///
    /// # Safety
    /// `src`'s planes must stay valid until the stream gets past this.
    pub unsafe fn measure_pq(&self, stream: &Stream, src: &YuvPicture, out: &crate::DeviceBuffer) -> Result<()> {
        anyhow::ensure!(out.len() >= 8, "the measurement needs 8 bytes");
        let mut a = src.args(&Target::SDR);
        a.manage = 0;
        out.fill(0, stream)?;
        let mut out = out.ptr();
        let mut args = [arg(&mut a), arg(&mut out)];
        let (bw, bh) = measure_blocks(src.width, src.height);
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.measure_pq.launch_2d(stream, bw, bh, &mut args) }
    }

    /// A `width` x `height` 8-bit RGBA picture of `src`, for a thumbnail.
    ///
    /// # Safety
    /// As for [`yuv_to_rgba8`](Self::yuv_to_rgba8), for the thumbnail's size.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn thumbnail(
        &self,
        stream: &Stream,
        src: &YuvPicture,
        target: &Target,
        out: DevicePtr,
        out_pitch: usize,
        width: u32,
        height: u32,
    ) -> Result<()> {
        let mut a = src.args(target);
        let (mut out, mut pitch, mut w, mut h) = (out, out_pitch as i32, width as i32, height as i32);
        let mut args = [arg(&mut a), arg(&mut out), arg(&mut pitch), arg(&mut w), arg(&mut h)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.yuv_to_rgba8_thumb.launch_2d(stream, width, height, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Detail put back lands where it was: a bright line in the video, VSR's picture flat
    /// grey, comes back as a line where the video's maps to. (Needs an NVIDIA GPU: passes
    /// without one.)
    #[test]
    fn recovered_detail_lands_in_place() {
        use crate::{Copy2d, DeviceBuffer, Mem};
        let Ok(cuda) = Cuda::get() else { return };
        let k = Kernels::get(cuda).unwrap();
        let stream = Stream::new(cuda).unwrap();
        for (sw, sh, bw, bh, lx, ly, want) in
            [(48u32, 32u32, 84u32, 56u32, 20u32, 10u32, (35u32, 18u32)), (1280, 720, 2212, 1244, 640, 360, (1106, 622))]
        {
            for ten_bit in [false, true] {
                let px = |v: u8| -> [u8; 4] {
                    if ten_bit {
                        let c = v as u32 * 1023 / 255;
                        (c | c << 10 | c << 20 | 3 << 30).to_le_bytes()
                    } else {
                        [v, v, v, 255]
                    }
                };
                // A line down column `lx` and across row `ly`.
                let mut src = vec![0u8; (sw * sh * 4) as usize];
                for y in 0..sh {
                    for x in 0..sw {
                        let v = if x == lx || y == ly { 230 } else { 128 };
                        src[((y * sw + x) * 4) as usize..][..4].copy_from_slice(&px(v));
                    }
                }
                let big: Vec<u8> = (0..bw * bh).flat_map(|_| px(128)).collect();
                let up = |host: &[u8], w: u32, h: u32| {
                    let (b, pitch) = DeviceBuffer::rows(cuda, w as usize * 4, h as usize).unwrap();
                    let c = Copy2d {
                        src: Mem::Host { ptr: host.as_ptr().cast(), pitch: w as usize * 4 },
                        dst: b.mem(pitch),
                        row_bytes: w as usize * 4,
                        rows: h as usize,
                    };
                    unsafe { c.enqueue(&stream).unwrap() };
                    (b, pitch)
                };
                let (sb, sp) = up(&src, sw, sh);
                let (bb, bp) = up(&big, bw, bh);
                let (res, rp) = DeviceBuffer::rows(cuda, Kernels::residual_row_bytes(sw), sh as usize).unwrap();
                let s = Packed { ptr: sb.ptr(), pitch: sp, width: sw, height: sh, ten_bit };
                let b = Packed { ptr: bb.ptr(), pitch: bp, width: bw, height: bh, ten_bit };
                unsafe { k.recover_detail(&stream, &s, &b, res.ptr(), rp, 1.0).unwrap() };
                let mut out = vec![0u8; (bw * bh * 4) as usize];
                let c = Copy2d {
                    src: bb.mem(bp),
                    dst: Mem::Host { ptr: out.as_mut_ptr().cast(), pitch: bw as usize * 4 },
                    row_bytes: bw as usize * 4,
                    rows: bh as usize,
                };
                unsafe { c.enqueue(&stream).unwrap() };
                stream.sync().unwrap();
                let grey = |x: u32, y: u32| -> u32 {
                    let p = &out[((y * bw + x) * 4) as usize..][..4];
                    if ten_bit { u32::from_le_bytes(p.try_into().unwrap()) & 1023 } else { p[0] as u32 }
                };
                // Column 20's centre, 20.5 of 48, is 35.875 of 84: pixel 35. Row 10's, 10.5 of 32, is
                // 18.375 of 56: pixel 18.
                let col = (0..bw).max_by_key(|&x| grey(x, 40)).unwrap();
                let row = (0..bh).max_by_key(|&y| grey(70, y)).unwrap();
                assert_eq!((col, row), want, "{sw}x{sh} ten_bit {ten_bit}");
                // Away from the lines, the grey's untouched.
                assert!(grey(5, 40).abs_diff(grey(6, 40)) <= 1);
            }
        }
    }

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
        // Must match the CUDA struct: 3 pointers, 8 ints, 15 floats, 4 ints, 16 floats,
        // 2 ints, 4 bytes' padding and a pointer.
        assert_eq!(std::mem::size_of::<YuvArgs>(), 216);
    }

    #[test]
    fn gamut_conversions() {
        // White stays white; the same gamut is the identity.
        for p in [Primaries::Bt2020, Primaries::Smpte170M, Primaries::DisplayP3, Primaries::Bt470M] {
            let m = p.conversion_to(Primaries::Bt709);
            for row in m {
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9, "{p:?} {m:?}");
            }
        }
        let id = Primaries::Bt709.conversion_to(Primaries::Bt709);
        assert!((id[0][0] - 1.0).abs() < 1e-12 && id[0][1].abs() < 1e-12);
        // The well-known BT.2020 to 709 matrix (BT.2087).
        let m = Primaries::Bt2020.conversion_to(Primaries::Bt709);
        let want = [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]];
        for r in 0..3 {
            for c in 0..3 {
                assert!((m[r][c] - want[r][c]).abs() < 1e-3, "{m:?}");
            }
        }
    }

    #[test]
    fn colour_stage_only_when_needed() {
        let sdr709 = Colours::default();
        assert_eq!(ColourStage::plan(&sdr709, &Target::SDR), None);
        let srgb = Colours { transfer: Transfer::Srgb, ..sdr709 };
        assert_eq!(ColourStage::plan(&srgb, &Target::SDR), None);
        let ntsc = Colours { primaries: Primaries::Smpte170M, ..sdr709 };
        let s = ColourStage::plan(&ntsc, &Target::SDR).unwrap();
        assert_eq!((s.in_tf, s.out_tf, s.tone_map), (Transfer::Gamma, Transfer::Gamma, None));
        let hdr10 = Colours { primaries: Primaries::Bt2020, transfer: Transfer::Pq, peak: 1000.0 };
        let s = ColourStage::plan(&hdr10, &Target::SDR).unwrap();
        assert_eq!((s.in_tf, s.out_tf, s.tone_map), (Transfer::Pq, Transfer::Gamma, Some((1000.0, 203.0))));
        let off = Target { tone_map: false, ..Target::SDR };
        assert_eq!(ColourStage::plan(&hdr10, &off).unwrap().tone_map, None);
        // HDR to an HDR display of its own kind: only tone mapped if it's brighter.
        let pq = |peak| Target { primaries: Primaries::Bt2020, transfer: Some(Transfer::Pq), peak, ..Target::SDR };
        assert_eq!(ColourStage::plan(&hdr10, &pq(1000.0)), None);
        let s = ColourStage::plan(&hdr10, &pq(600.0)).unwrap();
        assert_eq!((s.in_tf, s.out_tf, s.tone_map), (Transfer::Pq, Transfer::Pq, Some((1000.0, 600.0))));
    }

    #[test]
    fn pq_round_trip() {
        assert!((pq_nits(1.0) - 10000.0).abs() < 1.0);
        assert!((nits_pq(100.0) - 0.508).abs() < 1e-3);
        for n in [1.0, 100.0, 203.0, 1000.0, 4000.0] {
            assert!((pq_nits(nits_pq(n)) - n).abs() / n < 1e-3, "{n}");
        }
    }

    #[test]
    fn guesses() {
        assert_eq!(YuvMatrix::guess(720, 480, false), YuvMatrix::Bt601);
        assert_eq!(YuvMatrix::guess(1920, 1080, false), YuvMatrix::Bt709);
        assert_eq!(YuvMatrix::guess(3840, 2160, true), YuvMatrix::Bt2020);
    }
}
