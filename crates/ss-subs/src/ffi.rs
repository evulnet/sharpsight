//! The parts of libass's C API used here, as declared in its ass.h and ass_types.h (ISC
//! licensed, github.com/libass/libass). Everything else is opaque. These layouts haven't
//! changed since libass 0.14 (ASS_Style gained `Justify` then), and libass only ever adds
//! fields at the end of ASS_Image, which is fine as we never allocate one.

use std::ffi::{c_char, c_double, c_int, c_longlong, c_void};

pub type Library = c_void;
pub type Renderer = c_void;
pub type Track = c_void;

/// `ASS_Image`: one alpha mask in one colour, placed in the frame. A list, back to front.
#[repr(C)]
pub struct Image {
    pub w: c_int,
    pub h: c_int,
    pub stride: c_int,
    /// `stride * h` bytes of coverage (the last row may be only `w` long).
    pub bitmap: *const u8,
    /// 0xRRGGBBTT, where TT is transparency (0 is opaque).
    pub color: u32,
    pub dst_x: c_int,
    pub dst_y: c_int,
    pub next: *const Image,
    pub kind: c_int,
}

/// `ASS_Style`. libass copies its strings, so they only need to live for the call.
#[repr(C)]
pub struct Style {
    pub name: *const c_char,
    pub font_name: *const c_char,
    pub font_size: c_double,
    pub primary_colour: u32,
    pub secondary_colour: u32,
    pub outline_colour: u32,
    pub back_colour: u32,
    pub bold: c_int,
    pub italic: c_int,
    pub underline: c_int,
    pub strike_out: c_int,
    pub scale_x: c_double,
    pub scale_y: c_double,
    pub spacing: c_double,
    pub angle: c_double,
    pub border_style: c_int,
    pub outline: c_double,
    pub shadow: c_double,
    pub alignment: c_int,
    pub margin_l: c_int,
    pub margin_r: c_int,
    pub margin_v: c_int,
    pub encoding: c_int,
    pub treat_fontname_as_pattern: c_int,
    pub blur: c_double,
    pub justify: c_int,
}

/// `ASS_Hinting`: none, as the text is drawn at its final size and hinting only distorts it.
pub const HINTING_NONE: c_int = 0;
/// `ASS_ShapingLevel`: HarfBuzz shaping (ligatures, complex scripts).
pub const SHAPING_COMPLEX: c_int = 1;

/// `ASS_DefaultFontProvider`.
pub mod font_provider {
    use std::ffi::c_int;
    pub const AUTODETECT: c_int = 1;
    pub const CORETEXT: c_int = 2;
    pub const FONTCONFIG: c_int = 3;
    pub const DIRECTWRITE: c_int = 4;
}

/// `ASS_OverrideBits`.
pub mod override_bits {
    use std::ffi::c_int;
    /// Font name, size fields, colours, border and attributes, on events that look like dialogue.
    pub const STYLE: c_int = 1 << 0;
    /// Apply ass_set_font_scale only to events that look like dialogue.
    pub const SELECTIVE_FONT_SCALE: c_int = 1 << 1;
}

/// `VALIGN_SUB | HALIGN_CENTER`: bottom centre.
pub const ALIGN_BOTTOM_CENTRE: c_int = 2;

/// `ass_set_message_cb`'s callback. `args` is a `va_list`, which on every target we build for
/// is passed as a pointer.
pub type MessageCb = unsafe extern "C" fn(level: c_int, fmt: *const c_char, args: *mut c_void, data: *mut c_void);

/// Entry points, found when libass is loaded.
pub struct Fns {
    pub library_version: unsafe extern "C" fn() -> c_int,
    pub library_init: unsafe extern "C" fn() -> *mut Library,
    pub library_done: unsafe extern "C" fn(*mut Library),
    pub set_extract_fonts: unsafe extern "C" fn(*mut Library, c_int),
    pub set_message_cb: unsafe extern "C" fn(*mut Library, Option<MessageCb>, *mut c_void),
    pub add_font: unsafe extern "C" fn(*mut Library, *const c_char, *const c_char, c_int),
    pub get_available_font_providers: unsafe extern "C" fn(*mut Library, *mut *mut c_int, *mut usize),

    pub renderer_init: unsafe extern "C" fn(*mut Library) -> *mut Renderer,
    pub renderer_done: unsafe extern "C" fn(*mut Renderer),
    pub set_frame_size: unsafe extern "C" fn(*mut Renderer, c_int, c_int),
    pub set_storage_size: unsafe extern "C" fn(*mut Renderer, c_int, c_int),
    pub set_shaper: unsafe extern "C" fn(*mut Renderer, c_int),
    pub set_margins: unsafe extern "C" fn(*mut Renderer, c_int, c_int, c_int, c_int),
    pub set_use_margins: unsafe extern "C" fn(*mut Renderer, c_int),
    pub set_font_scale: unsafe extern "C" fn(*mut Renderer, c_double),
    pub set_hinting: unsafe extern "C" fn(*mut Renderer, c_int),
    pub set_line_position: unsafe extern "C" fn(*mut Renderer, c_double),
    pub set_fonts: unsafe extern "C" fn(*mut Renderer, *const c_char, *const c_char, c_int, *const c_char, c_int),
    pub set_selective_style_override_enabled: unsafe extern "C" fn(*mut Renderer, c_int),
    pub set_selective_style_override: unsafe extern "C" fn(*mut Renderer, *const Style),
    pub render_frame: unsafe extern "C" fn(*mut Renderer, *mut Track, c_longlong, *mut c_int) -> *const Image,

    pub new_track: unsafe extern "C" fn(*mut Library) -> *mut Track,
    pub free_track: unsafe extern "C" fn(*mut Track),
    pub process_codec_private: unsafe extern "C" fn(*mut Track, *mut c_char, c_int),
    pub process_chunk: unsafe extern "C" fn(*mut Track, *mut c_char, c_int, c_longlong, c_longlong),
    pub flush_events: unsafe extern "C" fn(*mut Track),
    pub read_memory: unsafe extern "C" fn(*mut Library, *mut c_char, usize, *mut c_char) -> *mut Track,
}
