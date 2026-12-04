//! FFmpeg in-process: demuxing, decoding (on NVDEC through CUDA where it can), audio and subtitles.
//!
//! [`Media`] opens a file (or bytes in memory) and reads [`Packet`]s from it; the decoders
//! ([`VideoDecoder`], [`AudioDecoder`], [`SubtitleDecoder`]) take those packets, possibly on
//! other threads. Everything is `Send`. Times are seconds on the file's own timeline (which
//! needn't start at 0: see [`MediaInfo::start_time`]).
//!
//! Video decodes on the GPU's decoder (NVDEC, through FFmpeg's CUDA hwaccel) into CUDA memory
//! when given a CUDA context, and otherwise, or when the GPU can't, on the CPU. Which, and
//! why, is [`VideoDecoder::path`].
//!
//! # Building
//!
//! FFmpeg 6.1 or newer is linked dynamically (avformat, avcodec, avutil, swresample and
//! swscale: LGPL). Rust talks only to a small C shim (`shim/`), compiled with the `cc` crate
//! against FFmpeg's headers, so no bindgen or clang is needed and FFmpeg's structs are never
//! mirrored in Rust. FFmpeg is found through, in this order:
//! - `SHARPSIGHT_FFMPEG_INCLUDE` and `SHARPSIGHT_FFMPEG_LIB`, naming the two folders;
//! - `SHARPSIGHT_FFMPEG_DIR`, a prefix holding `include/` and `lib/` (BtbN's Windows builds,
//!   as `scripts/fetch-ffmpeg.ps1` fetches them), or the same with a multiarch folder
//!   inside (`include/x86_64-linux-gnu/`, as Debian's and Ubuntu's -dev packages have it);
//! - pkg-config.
//!
//! At run time FFmpeg's shared libraries have to be findable: on Windows, the DLLs in the
//! build's `bin\` on PATH or next to the exe.

mod audio;
mod bitstream;
mod encode;
mod ffi;
mod format;
mod info;
mod media;
mod reason;
mod subtitle;
mod text;
mod video;

use std::ffi::{CStr, c_char, c_int};
use std::sync::Once;

use anyhow::{Result, bail};

pub use audio::{AudioChunk, AudioDecoder, AudioOutput};
pub use bitstream::{Bitstream, BitstreamCodec, Spdif};
pub use encode::{Encoder, EncoderOptions, Muxer, RgbFormat, has_encoder};
pub use format::{Memory, Plane, PlaneFormat};
pub use info::{
    Attachment, AudioInfo, Chapter, ChromaLocation, Colour, ColourRange, ContentLightLevel, Disposition, DolbyVision,
    FieldOrder, HdrMetadata, MasteringDisplay, MediaInfo, Rational, StreamInfo, StreamKind, SubtitleInfo, VideoInfo,
    h273,
};
pub use media::{Media, Packet};
pub use subtitle::{BitmapRect, SubEvent, SubtitleDecoder};
pub use text::decode_text;
pub use video::{CudaContext, DecodePath, PathWatch, VideoDecoder, VideoDecoderOptions, VideoFrame};

/// FFmpeg's version, as its libraries report it (such as "n8.1.4" or "6.1.1-3ubuntu5").
pub fn ffmpeg_version() -> String {
    init();
    // SAFETY: a static string.
    unsafe { cstr(ffi::ssm_version()) }.unwrap_or_default()
}

/// Sends FFmpeg's log to the `log` crate (target "ffmpeg"), once. Its level follows
/// `log::max_level()` at the time: FFmpeg's warnings and errors normally, more when debugging.
pub(crate) fn init() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let level = match log::max_level() {
            log::LevelFilter::Off => -8,
            log::LevelFilter::Error => ffi::level::ERROR,
            log::LevelFilter::Warn | log::LevelFilter::Info => ffi::level::WARNING,
            log::LevelFilter::Debug => ffi::level::VERBOSE,
            log::LevelFilter::Trace => ffi::level::DEBUG,
        };
        // SAFETY: the sink is a plain function that lives as long as the program.
        unsafe { ffi::ssm_init(log_sink, level) };
    });
}

unsafe extern "C" fn log_sink(level: c_int, line: *const c_char) {
    // SAFETY: FFmpeg hands a NUL-terminated line.
    let Some(line) = (unsafe { cstr(line) }) else { return };
    let level = match level {
        l if l <= ffi::level::ERROR => log::Level::Error,
        l if l <= ffi::level::WARNING => log::Level::Warn,
        l if l <= ffi::level::INFO => log::Level::Info,
        l if l <= ffi::level::VERBOSE => log::Level::Debug,
        _ => log::Level::Trace,
    };
    log::log!(target: "ffmpeg", level, "{line}");
}

/// A C string from FFmpeg or the shim, copied (lossily, should it not be UTF-8).
///
/// # Safety
/// `s` must be null or point to a NUL-terminated string.
pub(crate) unsafe fn cstr(s: *const c_char) -> Option<String> {
    if s.is_null() {
        return None;
    }
    // SAFETY: as the caller vouches.
    Some(unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned())
}

/// FFmpeg's message for an AVERROR code.
pub(crate) fn error_string(code: c_int) -> String {
    let mut buf = [0 as c_char; 128];
    // SAFETY: fills the buffer, NUL-terminated.
    unsafe {
        ffi::ssm_strerror(code, buf.as_mut_ptr(), buf.len());
        cstr(buf.as_ptr())
    }
    .unwrap_or_else(|| format!("error {code}"))
}

/// An error buffer for the shim's open functions.
pub(crate) struct ErrBuf([c_char; 512]);

impl ErrBuf {
    pub(crate) fn new() -> Self {
        Self([0; 512])
    }

    pub(crate) fn ptr(&mut self) -> *mut c_char {
        self.0.as_mut_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    /// The message the shim wrote, or FFmpeg's for `code` if it wrote none.
    pub(crate) fn message(&self, code: c_int) -> String {
        // SAFETY: zero-initialised, and the shim writes NUL-terminated strings.
        match unsafe { cstr(self.0.as_ptr()) } {
            Some(m) if !m.is_empty() => m,
            _ => error_string(code),
        }
    }
}

/// `Ok` for a shim call that succeeded (or said "again" or "end"), else FFmpeg's message.
pub(crate) fn check(code: c_int, what: &str) -> Result<c_int> {
    if code >= 0 { Ok(code) } else { bail!("{what}: {}", error_string(code)) }
}

/// A timestamp in seconds, or None if it isn't set.
pub(crate) fn seconds(ts: i64, num: c_int, den: c_int) -> Option<f64> {
    (ts != ffi::NOPTS && den != 0).then(|| ts as f64 * num as f64 / den as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestamps_to_seconds() {
        assert_eq!(seconds(90_000, 1, 90_000), Some(1.0));
        assert_eq!(seconds(1001, 1, 24_000), Some(1001.0 / 24_000.0));
        assert_eq!(seconds(ffi::NOPTS, 1, 1000), None);
        assert_eq!(seconds(5, 1, 0), None);
    }

    #[test]
    fn ffmpeg_messages() {
        // AVERROR(EINVAL) is -22 on every platform FFmpeg runs on.
        assert!(error_string(-22).to_lowercase().contains("invalid"), "{}", error_string(-22));
        assert!(!ffmpeg_version().is_empty());
    }
}
