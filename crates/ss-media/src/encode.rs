//! Encoding video (on NVENC, through FFmpeg) and writing files: for exporting enhanced video.
//!
//! An [`Encoder`] takes RGB pictures in system memory, converts them to YUV (on the CPU's
//! cores) and encodes them; a [`Muxer`] writes its packets, and streams copied from a
//! [`Media`] as they are, to a file.

use std::ffi::{CString, c_int};
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::media::url_for;
use crate::{ErrBuf, Media, Packet, check, ffi, init};

/// An encoder's settings.
#[derive(Debug, Clone)]
pub struct EncoderOptions {
    /// FFmpeg's name for it: "hevc_nvenc".
    pub codec: String,
    pub width: u32,
    pub height: u32,
    /// The frame rate, as a fraction.
    pub rate: (i32, i32),
    /// The time base the pictures' timestamps are in.
    pub time_base: (i32, i32),
    pub ten_bit: bool,
    /// HDR10 (PQ, BT.2020), else BT.709.
    pub hdr: bool,
    /// Constant quality (lower is better), else `bitrate`.
    pub quality: Option<u32>,
    /// Bits a second.
    pub bitrate: u64,
    /// "p1" (fastest) to "p7" (best).
    pub preset: String,
    /// Frames between keyframes.
    pub gop: u32,
}

/// A picture's layout in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RgbFormat {
    /// R, G, B, A: 8 bits each.
    Rgba8,
    /// 10 bits each of R (the low bits), G and B, then 2 of alpha, in 32.
    Rgb10,
    /// R, G, B, A: 16 bits each, little-endian.
    Rgba16,
}

pub struct Encoder {
    raw: *mut ffi::ssm_venc,
}

// SAFETY: the encoder is used from one thread at a time.
unsafe impl Send for Encoder {}

impl Encoder {
    /// `global_header`: the container wants the codec's headers apart ([`Muxer::global_header`]).
    pub fn new(o: &EncoderOptions, global_header: bool) -> Result<Self> {
        init();
        let codec = CString::new(o.codec.as_str())?;
        let preset = CString::new(o.preset.as_str())?;
        let opts = ffi::ssm_venc_opts {
            codec: codec.as_ptr(),
            width: o.width as c_int,
            height: o.height as c_int,
            rate_num: o.rate.0,
            rate_den: o.rate.1,
            tb_num: o.time_base.0,
            tb_den: o.time_base.1,
            ten_bit: o.ten_bit as c_int,
            hdr: o.hdr as c_int,
            cq: o.quality.map_or(0, |q| q.max(1) as c_int),
            bitrate: o.bitrate as i64,
            preset: preset.as_ptr(),
            gop: o.gop as c_int,
            global_header: global_header as c_int,
        };
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: the options' strings outlive the call; out-parameters.
        let code = unsafe { ffi::ssm_venc_open(&opts, &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("{} ({}x{}): {}", o.codec, o.width, o.height, err.message(code));
        }
        Ok(Self { raw })
    }

    /// Encodes a picture (`pitch` bytes a row, the encoder's size) at `pts`, in the time
    /// base it was opened with.
    pub fn send(&mut self, data: &[u8], pitch: usize, height: u32, format: RgbFormat, pts: i64) -> Result<()> {
        anyhow::ensure!(data.len() >= pitch * height as usize, "the picture's smaller than its size");
        let f = match format {
            RgbFormat::Rgba8 => 0,
            RgbFormat::Rgb10 => 1,
            RgbFormat::Rgba16 => 2,
        };
        // SAFETY: data holds `height` rows of `pitch` bytes (checked above), read in the call.
        check(unsafe { ffi::ssm_venc_send(self.raw, data.as_ptr(), pitch as c_int, f, pts) }, "encoding")?;
        Ok(())
    }

    /// Encodes a picture already in the encoder's YUV (NV12, or P010 if it's 10-bit): its
    /// luma plane and its interleaved chroma, rows `pitch` bytes apart, at `pts`.
    pub fn send_yuv(&mut self, y: &[u8], y_pitch: usize, uv: &[u8], uv_pitch: usize, height: u32, pts: i64) -> Result<()> {
        anyhow::ensure!(
            y.len() >= y_pitch * height as usize && uv.len() >= uv_pitch * height.div_ceil(2) as usize,
            "the picture's smaller than its size"
        );
        // SAFETY: the planes hold the rows checked above, read in the call.
        check(
            unsafe {
                ffi::ssm_venc_send_yuv(self.raw, y.as_ptr(), y_pitch as c_int, uv.as_ptr(), uv_pitch as c_int, pts)
            },
            "encoding",
        )?;
        Ok(())
    }

    /// No more pictures: what's left comes out of [`Encoder::receive`].
    pub fn finish(&mut self) -> Result<()> {
        // SAFETY: null is the end.
        check(unsafe { ffi::ssm_venc_send(self.raw, std::ptr::null(), 0, 0, 0) }, "finishing the encoding")?;
        Ok(())
    }

    /// A packet, if one's ready.
    pub fn receive(&mut self) -> Result<Option<Packet>> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: our encoder, and an out-parameter.
        match check(unsafe { ffi::ssm_venc_receive(self.raw, &mut raw) }, "encoding")? {
            ffi::OK => Ok(Some(Packet::wrap(raw))),
            _ => Ok(None),
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: ours, freed once.
        unsafe { ffi::ssm_venc_close(self.raw) };
    }
}

/// Writes a file.
pub struct Muxer {
    raw: *mut ffi::ssm_mux,
}

// SAFETY: used from one thread at a time.
unsafe impl Send for Muxer {}

impl Muxer {
    /// Creates the file; its kind from `format` ("mp4", "matroska") or else its name.
    pub fn create(path: &Path, format: Option<&str>) -> Result<Self> {
        init();
        let url = CString::new(url_for(path)?).context("the path has a NUL in it")?;
        let format = format.map(CString::new).transpose()?;
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: NUL-terminated strings, out-parameters.
        let code = unsafe {
            ffi::ssm_mux_open(
                url.as_ptr(),
                format.as_ref().map_or(std::ptr::null(), |f| f.as_ptr()),
                &mut raw,
                err.ptr(),
                err.len(),
            )
        };
        if code < 0 {
            bail!("{}", err.message(code));
        }
        Ok(Self { raw })
    }

    pub fn global_header(&self) -> bool {
        // SAFETY: ours.
        unsafe { ffi::ssm_mux_global_header(self.raw) != 0 }
    }

    /// Adds the encoder's stream; `turns`, quarter turns clockwise to show it upright.
    pub fn add_video(&mut self, e: &Encoder, turns: u32) -> Result<usize> {
        // SAFETY: both ours.
        let i = check(unsafe { ffi::ssm_mux_add_video(self.raw, e.raw, turns as c_int) }, "adding the video")?;
        Ok(i as usize)
    }

    /// Adds a copy of one of `src`'s streams; None if this kind of file can't hold it.
    pub fn add_copy(&mut self, src: &Media, stream: usize) -> Result<Option<usize>> {
        let mut index = 0;
        // SAFETY: both ours; an out-parameter.
        let code = check(
            unsafe { ffi::ssm_mux_add_copy(self.raw, src.raw, stream as c_int, &mut index) },
            "copying a stream",
        )?;
        Ok((code == ffi::OK).then_some(index as usize))
    }

    /// `src`'s chapters between `from` and `to` (seconds from the file's start).
    pub fn copy_chapters(&mut self, src: &Media, from: f64, to: f64) {
        // SAFETY: both ours.
        unsafe { ffi::ssm_mux_copy_chapters(self.raw, src.raw, from, to) };
    }

    /// Writes the file's header: after every stream's added.
    pub fn start(&mut self) -> Result<()> {
        let mut err = ErrBuf::new();
        // SAFETY: ours; an error buffer.
        let code = unsafe { ffi::ssm_mux_start(self.raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("{}", err.message(code));
        }
        Ok(())
    }

    /// Writes a packet to stream `index`, `offset` seconds earlier than its timestamps say.
    pub fn write(&mut self, index: usize, p: &Packet, offset: f64) -> Result<()> {
        let off = (offset * 1_000_000.0).round() as i64;
        // SAFETY: ours, and a packet we hold.
        check(unsafe { ffi::ssm_mux_write(self.raw, index as c_int, p.raw, off) }, "writing")?;
        Ok(())
    }

    /// Finishes the file (its index, and the like).
    pub fn finish(&mut self) -> Result<()> {
        // SAFETY: ours.
        check(unsafe { ffi::ssm_mux_finish(self.raw) }, "finishing the file")?;
        Ok(())
    }

    /// Bytes written so far.
    pub fn bytes(&self) -> u64 {
        // SAFETY: ours.
        unsafe { ffi::ssm_mux_bytes(self.raw) }.max(0) as u64
    }
}

impl Drop for Muxer {
    fn drop(&mut self) {
        // SAFETY: ours, freed once.
        unsafe { ffi::ssm_mux_close(self.raw) };
    }
}

/// Whether this FFmpeg has an encoder by that name (that a GPU can actually run is only
/// known on opening it).
pub fn has_encoder(name: &str) -> bool {
    init();
    let Ok(n) = CString::new(name) else { return false };
    // SAFETY: a NUL-terminated name.
    unsafe { ffi::ssm_has_encoder(n.as_ptr()) != 0 }
}
