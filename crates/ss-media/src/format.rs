//! Describing decoded pictures' memory layouts generically ([`PlaneFormat`]), so one
//! conversion kernel can read any of them; and choosing, for frames on the CPU, whether
//! they pass through as they are or go through swscale first.

use std::ffi::CStr;

use crate::ffi;
use crate::info::{ChromaLocation, Colour, ColourRange, h273};

/// Where a frame's planes are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    /// CUDA device memory (`CUdeviceptr`s), in the context the decoder was given.
    Cuda,
    /// Ordinary memory.
    Host,
}

/// One plane of a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    /// A `CUdeviceptr` for CUDA frames, a host pointer otherwise; cropping is applied.
    pub ptr: u64,
    /// Bytes from one row to the next.
    pub pitch: usize,
    /// In samples. For interleaved chroma, in U-V pairs (so each holds two values).
    pub width: u32,
    pub height: u32,
}

/// A YUV picture's layout: Y in plane 0, then U and V either interleaved in plane 1
/// (NV12, P010, P016, NV16, P210...) or in planes 1 and 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaneFormat {
    /// FFmpeg's name for it, such as "p010le".
    pub name: &'static str,
    /// Significant bits per sample, 8 to 16.
    pub bit_depth: u8,
    /// 1 or 2 (little-endian).
    pub bytes_per_sample: u8,
    /// log2 of chroma subsampling: 4:2:0 is (1, 1), 4:2:2 (1, 0), 4:4:4 (0, 0).
    pub chroma_shift_x: u8,
    pub chroma_shift_y: u8,
    /// U and V interleaved in one plane (U first).
    pub interleaved_uv: bool,
    /// Samples in the top bits of their bytes (P010 style), rather than the bottom
    /// (yuv420p10le style). True for 8- and 16-bit samples, which fill them.
    pub msb_aligned: bool,
}

impl PlaneFormat {
    /// The planes in memory: 2 with interleaved chroma, otherwise 3.
    pub fn plane_count(&self) -> usize {
        if self.interleaved_uv { 2 } else { 3 }
    }

    /// From a pixel format's descriptor, if it's a layout this describes.
    pub(crate) fn from_desc(d: &PixDesc) -> Option<Self> {
        if d.rgb || d.pal || d.is_float || d.hwaccel || d.bitstream || d.nb_components != 3 {
            return None;
        }
        let depth = d.depth[0];
        if !(8..=16).contains(&depth) || d.depth[1] != depth || d.depth[2] != depth {
            return None;
        }
        let bytes = if depth > 8 { 2 } else { 1 };
        if (d.big_endian && bytes > 1) || d.shift[1] != d.shift[0] || d.shift[2] != d.shift[0] {
            return None;
        }
        if d.shift[0] + depth > bytes * 8 {
            return None;
        }
        if !matches!((d.log2_chroma_w, d.log2_chroma_h), (1, 1) | (1, 0) | (0, 0)) {
            return None;
        }
        if d.plane[0] != 0 || d.step[0] != bytes || d.offset[0] != 0 {
            return None;
        }
        let planar = d.plane[1] == 1
            && d.plane[2] == 2
            && d.step[1] == bytes
            && d.step[2] == bytes
            && d.offset[1] == 0
            && d.offset[2] == 0;
        let interleaved = d.plane[1] == 1
            && d.plane[2] == 1
            && d.step[1] == 2 * bytes
            && d.step[2] == 2 * bytes
            && d.offset[1] == 0
            && d.offset[2] == bytes;
        if !planar && !interleaved {
            return None;
        }
        Some(Self {
            name: d.name,
            bit_depth: depth as u8,
            bytes_per_sample: bytes as u8,
            chroma_shift_x: d.log2_chroma_w as u8,
            chroma_shift_y: d.log2_chroma_h as u8,
            interleaved_uv: interleaved,
            msb_aligned: d.shift[0] + depth == bytes * 8,
        })
    }

    /// The planes of a picture `width` by `height` (after cropping), whose memory starts
    /// `crop_left` samples and `crop_top` rows into the planes at `data`.
    pub(crate) fn planes(
        &self,
        data: &[u64; 4],
        linesize: &[i32; 4],
        width: u32,
        height: u32,
        crop_left: u32,
        crop_top: u32,
    ) -> Vec<Plane> {
        let bytes = self.bytes_per_sample as u64;
        let (sx, sy) = (self.chroma_shift_x as u32, self.chroma_shift_y as u32);
        let up = |v: u32, s: u32| (v + (1 << s) - 1) >> s;
        (0..self.plane_count())
            .map(|i| {
                let pitch = linesize[i].max(0) as usize;
                let (w, h, left, top, per) = if i == 0 {
                    (width, height, crop_left, crop_top, bytes)
                } else {
                    let per = if self.interleaved_uv { 2 * bytes } else { bytes };
                    (up(width, sx), up(height, sy), crop_left >> sx, crop_top >> sy, per)
                };
                let offset = top as u64 * pitch as u64 + left as u64 * per;
                Plane { ptr: data[i] + offset, pitch, width: w, height: h }
            })
            .collect()
    }
}

/// A pixel format's descriptor, as the shim reads it from FFmpeg.
#[derive(Debug, Clone)]
pub(crate) struct PixDesc {
    pub name: &'static str,
    pub nb_components: i32,
    pub log2_chroma_w: i32,
    pub log2_chroma_h: i32,
    pub rgb: bool,
    pub pal: bool,
    pub alpha: bool,
    pub big_endian: bool,
    pub hwaccel: bool,
    pub bitstream: bool,
    pub is_float: bool,
    pub plane: [i32; 4],
    pub step: [i32; 4],
    pub offset: [i32; 4],
    pub shift: [i32; 4],
    pub depth: [i32; 4],
}

impl PixDesc {
    pub fn get(pix_fmt: i32) -> Option<Self> {
        if pix_fmt < 0 {
            return None;
        }
        let mut d: ffi::ssm_pix_desc = ffi::zeroed();
        // SAFETY: an out-parameter.
        if unsafe { ffi::ssm_pix_desc_get(pix_fmt, &mut d) } < 0 || d.name.is_null() {
            return None;
        }
        // SAFETY: descriptor names are static strings in libavutil, which stays loaded.
        let name: &'static CStr = unsafe { CStr::from_ptr(d.name) };
        Some(Self {
            name: name.to_str().unwrap_or("?"),
            nb_components: d.nb_components,
            log2_chroma_w: d.log2_chroma_w,
            log2_chroma_h: d.log2_chroma_h,
            rgb: d.rgb != 0,
            pal: d.pal != 0,
            alpha: d.alpha != 0,
            big_endian: d.big_endian != 0,
            hwaccel: d.hwaccel != 0,
            bitstream: d.bitstream != 0,
            is_float: d.is_float != 0,
            plane: d.plane,
            step: d.step,
            offset: d.offset,
            shift: d.shift,
            depth: d.depth,
        })
    }

    /// Bits of the deepest component (alpha aside).
    pub fn depth(&self) -> u8 {
        let n = self.colour_components();
        self.depth[..n].iter().copied().max().unwrap_or(8) as u8
    }

    fn colour_components(&self) -> usize {
        (if self.alpha { self.nb_components - 1 } else { self.nb_components }).clamp(1, 3) as usize
    }

    pub fn gray(&self) -> bool {
        !self.rgb && !self.pal && self.colour_components() == 1
    }

    /// "4:2:0" and so on, or "RGB" or "monochrome".
    pub fn chroma(&self) -> &'static str {
        if self.rgb || self.pal {
            return "RGB";
        }
        if self.gray() {
            return "monochrome";
        }
        match (self.log2_chroma_w, self.log2_chroma_h) {
            (0, 0) => "4:4:4",
            (1, 0) => "4:2:2",
            (1, 1) => "4:2:0",
            (2, 0) => "4:1:1",
            (2, 2) => "4:1:0",
            (0, 1) => "4:4:0",
            _ => "subsampled",
        }
    }

    /// FFmpeg's deprecated "J" formats, which mean full range whatever the frame says.
    fn jpeg(&self) -> bool {
        self.name.starts_with("yuvj")
    }
}

/// What to do with a frame decoded on the CPU.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HostLayout {
    /// Its layout is a [`PlaneFormat`] already; `colour` is the frame's, corrected.
    Pass { format: PlaneFormat, colour: Colour },
    /// swscale converts it to `to` first.
    Convert(Conversion),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Conversion {
    pub to: &'static str,
    pub src_full: bool,
    pub dst_full: bool,
    /// The YUV matrix for RGB input, or 0 to apply none (between YUV formats).
    pub matrix: i32,
    /// The converted picture's colour.
    pub colour: Colour,
}

/// Planar YUV at 8 or 9-16 bits (LE), NV12, P010 and the like pass through as they are;
/// anything else (RGB, paletted, gray, alpha, packed, 4:1:1, big-endian, float) is converted
/// to yuv420p if it's 8-bit 4:2:0 or gray, and to yuv444p16le otherwise.
pub(crate) fn host_layout(d: &PixDesc, colour: Colour) -> HostLayout {
    if let Some(format) = PlaneFormat::from_desc(d) {
        let mut colour = colour;
        if d.jpeg() {
            colour.range = ColourRange::Full;
        }
        return HostLayout::Pass { format, colour };
    }
    let small = d.depth() <= 8 && (d.gray() || (!d.rgb && !d.pal && d.log2_chroma_w == 1 && d.log2_chroma_h == 1));
    let to = if small { "yuv420p" } else { "yuv444p16le" };
    let chroma_location = if small { colour.chroma_location } else { ChromaLocation::Unspecified };
    HostLayout::Convert(if d.rgb || d.pal {
        // RGB is full range by nature; it becomes full-range BT.709 YCbCr, which swscale
        // can make without loss at 16 bits. Unspecified primaries and transfer are sRGB's.
        let specified = |v: u8, or: u8| if v == 2 || v == 0 { or } else { v };
        Conversion {
            to,
            src_full: true,
            dst_full: true,
            matrix: h273::matrix::BT709 as i32,
            colour: Colour {
                matrix: h273::matrix::BT709,
                primaries: specified(colour.primaries, h273::primaries::BT709),
                transfer: specified(colour.transfer, h273::transfer::IEC61966_2_1),
                range: ColourRange::Full,
                chroma_location,
            },
        }
    } else {
        // YUV to YUV keeps its matrix and range; swscale only moves samples. Gray is
        // full range unless it says otherwise (it's mostly from still images).
        let full = d.jpeg() || colour.range == ColourRange::Full || (d.gray() && colour.range != ColourRange::Limited);
        let range = if full { ColourRange::Full } else { colour.range };
        Conversion {
            to,
            src_full: full,
            dst_full: full,
            matrix: 0,
            colour: Colour { range, chroma_location, ..colour },
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Descriptors as FFmpeg's pixdesc.c has them (for the fields used here).
    fn desc(name: &'static str) -> PixDesc {
        let base = PixDesc {
            name,
            nb_components: 3,
            log2_chroma_w: 1,
            log2_chroma_h: 1,
            rgb: false,
            pal: false,
            alpha: false,
            big_endian: false,
            hwaccel: false,
            bitstream: false,
            is_float: false,
            plane: [0, 1, 2, 0],
            step: [1, 1, 1, 0],
            offset: [0, 0, 0, 0],
            shift: [0; 4],
            depth: [8, 8, 8, 0],
        };
        match name {
            "yuv420p" | "yuvj420p" => base,
            "yuv422p" => PixDesc { log2_chroma_h: 0, ..base },
            "yuv444p" => PixDesc { log2_chroma_w: 0, log2_chroma_h: 0, ..base },
            "yuv411p" => PixDesc { log2_chroma_w: 2, log2_chroma_h: 0, ..base },
            "yuv420p10le" => PixDesc { step: [2, 2, 2, 0], depth: [10, 10, 10, 0], ..base },
            "yuv420p10be" => PixDesc { step: [2, 2, 2, 0], depth: [10, 10, 10, 0], big_endian: true, ..base },
            "yuv444p16le" => {
                PixDesc { log2_chroma_w: 0, log2_chroma_h: 0, step: [2, 2, 2, 0], depth: [16, 16, 16, 0], ..base }
            }
            "nv12" => PixDesc { plane: [0, 1, 1, 0], step: [1, 2, 2, 0], offset: [0, 0, 1, 0], ..base },
            "nv21" => PixDesc { plane: [0, 1, 1, 0], step: [1, 2, 2, 0], offset: [0, 1, 0, 0], ..base },
            "p010le" => PixDesc {
                plane: [0, 1, 1, 0],
                step: [2, 4, 4, 0],
                offset: [0, 0, 2, 0],
                shift: [6, 6, 6, 0],
                depth: [10, 10, 10, 0],
                ..base
            },
            "p216le" => PixDesc {
                log2_chroma_h: 0,
                plane: [0, 1, 1, 0],
                step: [2, 4, 4, 0],
                offset: [0, 0, 2, 0],
                depth: [16, 16, 16, 0],
                ..base
            },
            "yuva420p" => {
                PixDesc { nb_components: 4, alpha: true, plane: [0, 1, 2, 3], step: [1; 4], depth: [8; 4], ..base }
            }
            "gray" => PixDesc { nb_components: 1, log2_chroma_w: 0, log2_chroma_h: 0, ..base },
            "gray10le" => {
                PixDesc { nb_components: 1, log2_chroma_w: 0, log2_chroma_h: 0, step: [2; 4], depth: [10; 4], ..base }
            }
            "rgb24" => PixDesc {
                rgb: true,
                log2_chroma_w: 0,
                log2_chroma_h: 0,
                plane: [0; 4],
                step: [3, 3, 3, 0],
                offset: [0, 1, 2, 0],
                ..base
            },
            "gbrp" => PixDesc { rgb: true, log2_chroma_w: 0, log2_chroma_h: 0, plane: [2, 0, 1, 0], ..base },
            "pal8" => PixDesc { pal: true, nb_components: 1, log2_chroma_w: 0, log2_chroma_h: 0, ..base },
            "yuyv422" => PixDesc { log2_chroma_h: 0, plane: [0; 4], step: [2, 4, 4, 0], offset: [0, 1, 3, 0], ..base },
            other => panic!("no test descriptor for {other}"),
        }
    }

    fn pass(name: &'static str) -> PlaneFormat {
        match host_layout(&desc(name), Colour::default()) {
            HostLayout::Pass { format, .. } => format,
            HostLayout::Convert(c) => panic!("{name} would be converted to {}", c.to),
        }
    }

    fn convert(name: &'static str, colour: Colour) -> Conversion {
        match host_layout(&desc(name), colour) {
            HostLayout::Convert(c) => c,
            HostLayout::Pass { .. } => panic!("{name} would pass through"),
        }
    }

    #[test]
    fn describes_layouts() {
        let f = pass("yuv420p");
        assert_eq!((f.bit_depth, f.bytes_per_sample, f.chroma_shift_x, f.chroma_shift_y), (8, 1, 1, 1));
        assert!(!f.interleaved_uv && f.msb_aligned);
        assert_eq!(f.plane_count(), 3);

        let f = pass("yuv420p10le");
        assert_eq!((f.bit_depth, f.bytes_per_sample), (10, 2));
        assert!(!f.msb_aligned, "yuv420p10le holds samples in the low bits");

        let f = pass("p010le");
        assert_eq!((f.bit_depth, f.bytes_per_sample, f.chroma_shift_y), (10, 2, 1));
        assert!(f.interleaved_uv && f.msb_aligned);
        assert_eq!(f.plane_count(), 2);

        let f = pass("nv12");
        assert!(f.interleaved_uv);
        let f = pass("p216le");
        assert_eq!((f.bit_depth, f.chroma_shift_x, f.chroma_shift_y), (16, 1, 0));
        let f = pass("yuv444p16le");
        assert_eq!((f.chroma_shift_x, f.chroma_shift_y), (0, 0));
        assert_eq!(pass("yuv422p").chroma_shift_y, 0);
    }

    #[test]
    fn jpeg_formats_pass_as_full_range() {
        match host_layout(&desc("yuvj420p"), Colour::default()) {
            HostLayout::Pass { colour, .. } => assert_eq!(colour.range, ColourRange::Full),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn converts_what_isnt_planar_yuv() {
        assert_eq!(convert("nv21", Colour::default()).to, "yuv420p");
        assert_eq!(convert("yuva420p", Colour::default()).to, "yuv420p");
        assert_eq!(convert("gray", Colour::default()).to, "yuv420p");
        assert_eq!(convert("gray10le", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("yuv411p", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("yuv420p10be", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("yuyv422", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("rgb24", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("gbrp", Colour::default()).to, "yuv444p16le");
        assert_eq!(convert("pal8", Colour::default()).to, "yuv444p16le");
    }

    #[test]
    fn describes_converted_colour() {
        // RGB: full-range BT.709 YCbCr, sRGB unless it says otherwise.
        let c = convert("rgb24", Colour::default());
        assert_eq!((c.matrix, c.src_full, c.dst_full), (1, true, true));
        assert_eq!(c.colour.matrix, h273::matrix::BT709);
        assert_eq!(c.colour.primaries, h273::primaries::BT709);
        assert_eq!(c.colour.transfer, h273::transfer::IEC61966_2_1);
        assert_eq!(c.colour.range, ColourRange::Full);
        let pq =
            Colour { transfer: h273::transfer::SMPTE2084, primaries: h273::primaries::BT2020, ..Colour::default() };
        let c = convert("gbrp", pq);
        assert_eq!((c.colour.transfer, c.colour.primaries), (h273::transfer::SMPTE2084, h273::primaries::BT2020));

        // Gray: full range unless marked limited.
        let c = convert("gray", Colour::default());
        assert!(c.src_full && c.dst_full);
        assert_eq!(c.colour.range, ColourRange::Full);
        let c = convert("gray", Colour { range: ColourRange::Limited, ..Colour::default() });
        assert!(!c.src_full && !c.dst_full);

        // YUV: kept as it is, matrix and range.
        let bt601 = Colour { matrix: h273::matrix::SMPTE170M, range: ColourRange::Limited, ..Colour::default() };
        let c = convert("yuv411p", bt601);
        assert_eq!((c.matrix, c.src_full, c.dst_full), (0, false, false));
        assert_eq!(c.colour.matrix, h273::matrix::SMPTE170M);
        assert_eq!(c.colour.range, ColourRange::Limited);
        assert_eq!(c.colour.chroma_location, ChromaLocation::Unspecified);
        let left = Colour { chroma_location: ChromaLocation::Left, ..Colour::default() };
        assert_eq!(convert("nv21", left).colour.chroma_location, ChromaLocation::Left);
    }

    #[test]
    fn plane_pointers_apply_cropping() {
        let data = [1_000_000, 2_000_000, 3_000_000, 0];
        let linesize = [2048, 2048, 0, 0];
        // P010, 1920x1080 shown from (8, 4) in.
        let planes = pass("p010le").planes(&data, &linesize, 1920, 1080, 8, 4);
        assert_eq!(planes.len(), 2);
        assert_eq!(planes[0], Plane { ptr: 1_000_000 + 4 * 2048 + 8 * 2, pitch: 2048, width: 1920, height: 1080 });
        assert_eq!(planes[1], Plane { ptr: 2_000_000 + 2 * 2048 + 4 * 4, pitch: 2048, width: 960, height: 540 });

        // Planar 4:2:0, odd size: chroma rounds up.
        let linesize = [640, 320, 320, 0];
        let planes = pass("yuv420p").planes(&data, &linesize, 639, 479, 0, 0);
        assert_eq!(planes.len(), 3);
        assert_eq!((planes[1].width, planes[1].height), (320, 240));
        assert_eq!(planes[2].ptr, 3_000_000);
    }
}
