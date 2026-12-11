//! Subtitles drawn with libass (text) or from bitmaps (PGS, VobSub), at the display's resolution.
//!
//! Subtitles are drawn after the video has been upscaled, at the size they'll be shown, so
//! text stays sharp however small the video is. Everything here produces [`Bitmap`]s in
//! display pixels, premultiplied RGBA, for the renderer to blend over the video.
//!
//! libass isn't linked: [`Library::get`] loads it at run time (libass.so.9 on Linux; ass.dll
//! next to the exe on Windows, which scripts/fetch-libass.ps1 fetches), so a missing libass
//! only means no text subtitles.

mod bitmap;
mod composite;
pub mod ffi;
pub mod language;
mod renderer;
pub mod sidecar;
pub mod text;

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

pub use bitmap::{BitmapSubs, SourcePixels, SourceRect};
pub use renderer::{FFMPEG_DEFAULT_HEADER, PlainStyle, Renderer, Settings, Track};

/// A rectangle in display pixels. It may reach outside the display (when the video is
/// zoomed past its edges).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub fn new(x: i32, y: i32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    pub(crate) fn right(&self) -> i32 {
        self.x + self.w as i32
    }

    pub(crate) fn bottom(&self) -> i32 {
        self.y + self.h as i32
    }
}

/// An image to blend over the video at (`x`, `y`) in display pixels: `w * h` pixels of
/// premultiplied RGBA, rows packed (`w * 4` bytes each). Blend with `ONE, ONE_MINUS_SRC_ALPHA`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bitmap {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

/// What to draw over one video frame. The bitmaps never overlap one another (overlapping
/// pieces are composited into one on the CPU), so they can be drawn in any order, each as
/// one texture upload and one quad. There are few of them: usually one per block of text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Frame {
    /// The display size the bitmaps were drawn for.
    pub width: u32,
    pub height: u32,
    pub bitmaps: Vec<Bitmap>,
}

impl Frame {
    pub fn is_empty(&self) -> bool {
        self.bitmaps.is_empty()
    }
}

/// libass, loaded.
pub struct Library {
    pub fns: ffi::Fns,
    /// libass's `LIBASS_VERSION` number (0x01701000 is 0.17.1).
    pub version: u32,
    /// Where it was loaded from (or the name it was found by).
    pub path: PathBuf,
    _lib: libloading::Library,
}

impl Library {
    /// libass, loaded the first time. An error says it's missing (the player then shows
    /// "subtitles need libass") or unusable.
    pub fn get() -> Result<&'static Library> {
        static LIB: OnceLock<Result<Library, String>> = OnceLock::new();
        LIB.get_or_init(|| Self::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load() -> Result<Self> {
        let mut tried = Vec::new();
        for candidate in candidates() {
            // SAFETY: libass, whose initialisers are safe to run.
            match unsafe { libloading::Library::new(&candidate) } {
                Ok(lib) => {
                    let fns =
                        resolve(&lib).with_context(|| format!("{} isn't a usable libass", candidate.display()))?;
                    // SAFETY: no arguments.
                    let version = unsafe { (fns.library_version)() } as u32;
                    if version < 0x01400000 {
                        bail!(
                            "{} is libass {}, and 0.14 or newer is needed",
                            candidate.display(),
                            version_string(version)
                        );
                    }
                    log::info!("libass {} from {}", version_string(version), candidate.display());
                    return Ok(Self { fns, version, path: candidate, _lib: lib });
                }
                Err(e) => tried.push(format!("{} ({e})", candidate.display())),
            }
        }
        bail!("libass isn't installed (tried {})", tried.join("; "))
    }

    /// The version as text, such as "0.17.1".
    pub fn version_string(&self) -> String {
        version_string(self.version)
    }
}

/// LIBASS_VERSION's hex digits read as decimal ones: 0x01701000 is 0, 17, 01 (then a build number).
fn version_string(v: u32) -> String {
    let s = format!("{v:08x}");
    let num = |r: std::ops::Range<usize>| s[r].parse::<u32>().unwrap_or(0);
    format!("{}.{}.{}", num(0..1), num(1..3), num(3..5))
}

/// Overrides the places libass is looked for: a directory holding it.
pub const DIR_ENV: &str = "SHARPSIGHT_LIBASS_DIR";

#[cfg(windows)]
const NAMES: &[&str] = &["ass.dll", "libass-9.dll", "libass.dll"];
#[cfg(target_os = "macos")]
const NAMES: &[&str] = &["libass.9.dylib", "libass.dylib"];
#[cfg(not(any(windows, target_os = "macos")))]
const NAMES: &[&str] = &["libass.so.9", "libass.so"];

/// Where package managers put it, which the Mac's loader doesn't search by name (Homebrew,
/// then MacPorts).
#[cfg(target_os = "macos")]
const SYSTEM_DIRS: &[&str] = &["/opt/homebrew/lib", "/usr/local/lib", "/opt/local/lib"];
#[cfg(not(target_os = "macos"))]
const SYSTEM_DIRS: &[&str] = &[];

/// Where to look, in order: the directory from [`DIR_ENV`], next to the exe (and its
/// "libass" subdirectory), on Macs the package managers' folders, then by name from the
/// system's library path.
fn candidates() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = std::env::var_os(DIR_ENV) {
        dirs.push(PathBuf::from(d));
    }
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|e| e.parent().map(PathBuf::from)) {
        dirs.push(exe_dir.clone());
        dirs.push(exe_dir.join("libass"));
        // Sharpsight.app/Contents/Frameworks, next to Contents/MacOS.
        if cfg!(target_os = "macos") {
            dirs.push(exe_dir.join("../Frameworks"));
        }
    }
    dirs.extend(SYSTEM_DIRS.iter().map(PathBuf::from));
    let mut out = Vec::new();
    for dir in dirs {
        for name in NAMES {
            let p = dir.join(name);
            if p.is_file() {
                out.push(p);
            }
        }
    }
    // By name last, so the system loader's own search (LD_LIBRARY_PATH, ldconfig) applies.
    out.extend(NAMES.iter().map(PathBuf::from));
    out
}

fn resolve(lib: &libloading::Library) -> Result<ffi::Fns> {
    fn find<T: Copy>(lib: &libloading::Library, name: &str) -> Result<T> {
        let symbol = format!("{name}\0");
        // SAFETY: the type is the one ass.h declares for `name`.
        let s = unsafe { lib.get::<T>(symbol.as_bytes()) }.with_context(|| format!("it has no {name}"))?;
        Ok(*s)
    }
    Ok(ffi::Fns {
        library_version: find(lib, "ass_library_version")?,
        library_init: find(lib, "ass_library_init")?,
        library_done: find(lib, "ass_library_done")?,
        set_extract_fonts: find(lib, "ass_set_extract_fonts")?,
        set_message_cb: find(lib, "ass_set_message_cb")?,
        add_font: find(lib, "ass_add_font")?,
        get_available_font_providers: find(lib, "ass_get_available_font_providers")?,
        renderer_init: find(lib, "ass_renderer_init")?,
        renderer_done: find(lib, "ass_renderer_done")?,
        set_frame_size: find(lib, "ass_set_frame_size")?,
        set_storage_size: find(lib, "ass_set_storage_size")?,
        set_shaper: find(lib, "ass_set_shaper")?,
        set_margins: find(lib, "ass_set_margins")?,
        set_use_margins: find(lib, "ass_set_use_margins")?,
        set_font_scale: find(lib, "ass_set_font_scale")?,
        set_hinting: find(lib, "ass_set_hinting")?,
        set_line_position: find(lib, "ass_set_line_position")?,
        set_fonts: find(lib, "ass_set_fonts")?,
        set_selective_style_override_enabled: find(lib, "ass_set_selective_style_override_enabled")?,
        set_selective_style_override: find(lib, "ass_set_selective_style_override")?,
        render_frame: find(lib, "ass_render_frame")?,
        new_track: find(lib, "ass_new_track")?,
        free_track: find(lib, "ass_free_track")?,
        process_codec_private: find(lib, "ass_process_codec_private")?,
        process_chunk: find(lib, "ass_process_chunk")?,
        flush_events: find(lib, "ass_flush_events")?,
        read_memory: find(lib, "ass_read_memory")?,
    })
}

/// libass's messages, into our log. Its levels run 0 (fatal) to 7 (debug); 4 and up are chatty.
pub(crate) unsafe extern "C" fn message(level: c_int, fmt: *const c_char, args: *mut c_void, _data: *mut c_void) {
    let mut buf = [0u8; 1024];
    // SAFETY: libass's printf-style format and its arguments, formatted once.
    let text = unsafe { format_message(&mut buf, fmt, args) };
    let text = text.trim_end();
    match level {
        0..=1 => log::error!("libass: {text}"),
        2 => log::warn!("libass: {text}"),
        3..=4 => log::debug!("libass: {text}"),
        _ => log::trace!("libass: {text}"),
    }
}

/// # Safety
/// `fmt` and `args` must be a printf-style format and its `va_list`, used only this once.
unsafe fn format_message(buf: &mut [u8], fmt: *const c_char, args: *mut c_void) -> std::borrow::Cow<'_, str> {
    #[cfg(not(windows))]
    {
        unsafe extern "C" {
            fn vsnprintf(s: *mut c_char, n: usize, fmt: *const c_char, args: *mut c_void) -> c_int;
        }
        // SAFETY: `buf` holds `n` bytes; vsnprintf truncates and NUL-terminates.
        unsafe { vsnprintf(buf.as_mut_ptr().cast(), buf.len(), fmt, args) };
    }
    #[cfg(windows)]
    {
        // The UCRT exports no vsnprintf (its header inlines it into this call).
        unsafe extern "C" {
            fn __stdio_common_vsprintf(
                options: u64,
                s: *mut c_char,
                n: usize,
                fmt: *const c_char,
                locale: *mut c_void,
                args: *mut c_void,
            ) -> c_int;
        }
        // 2 is _CRT_INTERNAL_PRINTF_STANDARD_SNPRINTF_BEHAVIOR: truncate and NUL-terminate.
        // SAFETY: as above.
        unsafe { __stdio_common_vsprintf(2, buf.as_mut_ptr().cast(), buf.len(), fmt, std::ptr::null_mut(), args) };
    }
    if let Some(last) = buf.last_mut() {
        *last = 0;
    }
    CStr::from_bytes_until_nul(buf).map(|s| s.to_string_lossy()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_numbers_read_as_decimal() {
        assert_eq!(version_string(0x01701000), "0.17.1");
        assert_eq!(version_string(0x01400000), "0.14.0");
    }
}
