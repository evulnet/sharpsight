//! The C shim's API (shim/shim.h), declared by hand: only its own handles and plain structs,
//! never FFmpeg's, so nothing here depends on the FFmpeg version.

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub const OK: c_int = 0;
pub const AGAIN: c_int = 1;
pub const EOF: c_int = 2;

pub const KIND_VIDEO: c_int = 0;
pub const KIND_AUDIO: c_int = 1;
pub const KIND_SUBTITLE: c_int = 2;

pub const DISP_DEFAULT: c_uint = 1;
pub const DISP_FORCED: c_uint = 2;
pub const DISP_HEARING_IMPAIRED: c_uint = 4;
pub const DISP_VISUAL_IMPAIRED: c_uint = 8;
pub const DISP_COMMENT: c_uint = 16;
pub const DISP_ATTACHED_PIC: c_uint = 32;

pub const HW_OFF: c_int = 0;
pub const HW_NO_CUDA: c_int = 1;
pub const HW_NO_CONFIG: c_int = 2;
pub const HW_DEVICE_FAILED: c_int = 3;
pub const HW_PENDING: c_int = 4;
pub const HW_TRYING: c_int = 5;
pub const HW_NOT_OFFERED: c_int = 6;
pub const HW_INIT_FAILED: c_int = 7;

pub const MAX_MESSAGES: usize = 12;
pub const MESSAGE_LEN: usize = 240;

/// FFmpeg's AV_NOPTS_VALUE: a timestamp that isn't set.
pub const NOPTS: i64 = i64::MIN;

/// FFmpeg's log levels (AV_LOG_*).
pub mod level {
    pub const ERROR: i32 = 16;
    pub const WARNING: i32 = 24;
    pub const INFO: i32 = 32;
    pub const VERBOSE: i32 = 40;
    pub const DEBUG: i32 = 48;
}

#[repr(C)]
pub struct ssm_media {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_packet {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_vdec {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_frame {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_adec {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_sdec {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_spdif {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_venc {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ssm_mux {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ssm_venc_opts {
    pub codec: *const c_char,
    pub width: c_int,
    pub height: c_int,
    pub rate_num: c_int,
    pub rate_den: c_int,
    pub tb_num: c_int,
    pub tb_den: c_int,
    pub ten_bit: c_int,
    pub hdr: c_int,
    pub cq: c_int,
    pub bitrate: i64,
    pub preset: *const c_char,
    pub gop: c_int,
    pub global_header: c_int,
}

pub type ssm_log_fn = unsafe extern "C" fn(level: c_int, line: *const c_char);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ssm_colour {
    pub matrix: c_int,
    pub primaries: c_int,
    pub transfer: c_int,
    pub range: c_int,
    pub chroma_location: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ssm_hdr {
    pub has_primaries: c_int,
    pub has_luminance: c_int,
    pub primaries: [[f64; 2]; 3],
    pub white: [f64; 2],
    pub min_luminance: f64,
    pub max_luminance: f64,
    pub has_light_level: c_int,
    pub max_cll: c_uint,
    pub max_fall: c_uint,
}

#[repr(C)]
pub struct ssm_media_info {
    pub duration: i64,
    pub start_time: i64,
    pub bit_rate: i64,
    pub nb_streams: c_int,
    pub nb_chapters: c_int,
    pub format_name: *const c_char,
    pub format_long_name: *const c_char,
}

#[repr(C)]
pub struct ssm_stream_info {
    pub index: c_int,
    pub kind: c_int,
    pub codec_id: c_int,
    pub codec_name: *const c_char,
    pub codec_long_name: *const c_char,
    pub profile_name: *const c_char,
    pub disposition: c_uint,
    pub tb_num: c_int,
    pub tb_den: c_int,
    pub start_time: i64,
    pub duration: i64,
    pub bit_rate: i64,

    pub width: c_int,
    pub height: c_int,
    pub sar_num: c_int,
    pub sar_den: c_int,
    pub avg_rate_num: c_int,
    pub avg_rate_den: c_int,
    pub r_rate_num: c_int,
    pub r_rate_den: c_int,
    pub pix_fmt: c_int,
    pub colour: ssm_colour,
    pub field_order: c_int,
    pub has_rotation: c_int,
    pub rotation: f64,
    pub hdr: ssm_hdr,
    pub has_dovi: c_int,
    pub dovi_profile: c_int,
    pub dovi_level: c_int,
    pub dovi_rpu: c_int,
    pub dovi_el: c_int,
    pub dovi_bl: c_int,
    pub dovi_compat_id: c_int,
    pub has_hdr10plus: c_int,

    pub sample_rate: c_int,
    pub channels: c_int,
    pub channel_layout: [c_char; 128],

    pub subtitle_bitmap: c_int,
    pub subtitle_text: c_int,
}

#[repr(C)]
pub struct ssm_chapter {
    pub start: f64,
    pub end: f64,
    pub title: *const c_char,
}

#[repr(C)]
#[derive(Default)]
pub struct ssm_packet_info {
    pub stream: c_int,
    pub key: c_int,
    pub size: c_int,
    pub pts: i64,
    pub dts: i64,
    pub duration: i64,
    pub tb_num: c_int,
    pub tb_den: c_int,
}

#[repr(C)]
pub struct ssm_pix_desc {
    pub name: *const c_char,
    pub nb_components: c_int,
    pub log2_chroma_w: c_int,
    pub log2_chroma_h: c_int,
    pub rgb: c_int,
    pub pal: c_int,
    pub alpha: c_int,
    pub big_endian: c_int,
    pub hwaccel: c_int,
    pub bitstream: c_int,
    pub is_float: c_int,
    pub plane: [c_int; 4],
    pub step: [c_int; 4],
    pub offset: [c_int; 4],
    pub shift: [c_int; 4],
    pub depth: [c_int; 4],
}

#[repr(C)]
pub struct ssm_vdec_opts {
    pub cuda_ctx: *mut c_void,
    pub videotoolbox: c_int,
    pub extra_hw_frames: c_int,
    pub threads: c_int,
}

#[repr(C)]
pub struct ssm_vdec_status {
    pub serial: c_int,
    pub hw_state: c_int,
    pub device_error: c_int,
    pub codec_id: c_int,
    pub profile: c_int,
    pub sw_pix_fmt: c_int,
    pub width: c_int,
    pub height: c_int,
    pub hw_only: c_int,
    pub hw_frames: c_int,
    pub nb_messages: c_int,
    pub messages: [[c_char; MESSAGE_LEN]; MAX_MESSAGES],
}

#[repr(C)]
pub struct ssm_frame_info {
    pub format: c_int,
    pub sw_format: c_int,
    pub cuda: c_int,
    pub width: c_int,
    pub height: c_int,
    pub crop_left: c_int,
    pub crop_top: c_int,
    pub pts: i64,
    pub duration: i64,
    pub tb_num: c_int,
    pub tb_den: c_int,
    pub key: c_int,
    pub interlaced: c_int,
    pub top_field_first: c_int,
    pub repeat_pict: c_int,
    pub sar_num: c_int,
    pub sar_den: c_int,
    pub colour: ssm_colour,
    pub hdr: ssm_hdr,
    pub hdr10plus: c_int,
    pub dovi: c_int,
    pub data: [u64; 4],
    pub linesize: [c_int; 4],
}

#[repr(C)]
pub struct ssm_audio_chunk {
    pub samples: *const f32,
    pub frames: c_int,
    pub has_pts: c_int,
    pub pts: f64,
}

#[repr(C)]
pub struct ssm_sub_info {
    pub pts: i64,
    pub start_ms: c_uint,
    pub end_ms: c_uint,
    pub nb_rects: c_int,
    pub width: c_int,
    pub height: c_int,
}

#[repr(C)]
pub struct ssm_sub_rect {
    pub bitmap: c_int,
    pub x: c_int,
    pub y: c_int,
    pub w: c_int,
    pub h: c_int,
    pub nb_colors: c_int,
    pub data: *const u8,
    pub linesize: c_int,
    pub palette: *const u32,
    pub ass: *const c_char,
    pub text: *const c_char,
}

/// Zeroed, for the shim to fill in.
pub fn zeroed<T>() -> T {
    // SAFETY: only used for the plain structs above, for which all-zero is valid (null
    // pointers and zero numbers).
    unsafe { std::mem::zeroed() }
}

unsafe extern "C" {
    pub fn ssm_init(sink: ssm_log_fn, level: c_int);
    pub fn ssm_version() -> *const c_char;
    pub fn ssm_strerror(err: c_int, buf: *mut c_char, len: usize);
    #[cfg(test)]
    pub fn ssm_sizeof(which: c_int) -> usize;
    pub fn ssm_codec_name(codec_id: c_int) -> *const c_char;
    pub fn ssm_profile_name(codec_id: c_int, profile: c_int) -> *const c_char;
    pub fn ssm_pix_desc_get(pix_fmt: c_int, out: *mut ssm_pix_desc) -> c_int;

    pub fn ssm_open(url: *const c_char, out: *mut *mut ssm_media, err: *mut c_char, err_len: usize) -> c_int;
    pub fn ssm_open_memory(
        data: *const u8,
        len: usize,
        name_hint: *const c_char,
        out: *mut *mut ssm_media,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_close(m: *mut ssm_media);
    pub fn ssm_media_get_info(m: *mut ssm_media, out: *mut ssm_media_info);
    pub fn ssm_stream_get_info(m: *mut ssm_media, index: c_int, out: *mut ssm_stream_info);
    pub fn ssm_metadata(m: *mut ssm_media, stream: c_int, key: *const c_char) -> *const c_char;
    pub fn ssm_attachment(m: *mut ssm_media, stream: c_int, data: *mut *const u8, len: *mut usize) -> c_int;
    pub fn ssm_chapter_get(m: *mut ssm_media, index: c_int, out: *mut ssm_chapter);
    pub fn ssm_best_stream(m: *mut ssm_media, kind: c_int, related: c_int) -> c_int;
    pub fn ssm_read(m: *mut ssm_media, out: *mut *mut ssm_packet) -> c_int;
    pub fn ssm_seek(m: *mut ssm_media, ts: i64) -> c_int;

    pub fn ssm_packet_get_info(p: *const ssm_packet, out: *mut ssm_packet_info);
    pub fn ssm_packet_free(p: *mut ssm_packet);

    pub fn ssm_vdec_open(
        m: *mut ssm_media,
        stream: c_int,
        opts: *const ssm_vdec_opts,
        out: *mut *mut ssm_vdec,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_vdec_close(d: *mut ssm_vdec);
    pub fn ssm_vdec_send(d: *mut ssm_vdec, p: *const ssm_packet) -> c_int;
    pub fn ssm_vdec_receive(d: *mut ssm_vdec, out: *mut *mut ssm_frame) -> c_int;
    pub fn ssm_vdec_flush(d: *mut ssm_vdec);
    pub fn ssm_vdec_serial(d: *mut ssm_vdec) -> c_int;
    pub fn ssm_vdec_get_status(d: *mut ssm_vdec, out: *mut ssm_vdec_status);
    pub fn ssm_vdec_convert(
        d: *mut ssm_vdec,
        f: *mut ssm_frame,
        format: *const c_char,
        src_full: c_int,
        dst_full: c_int,
        dst_matrix: c_int,
    ) -> c_int;
    pub fn ssm_frame_get_info(f: *const ssm_frame, out: *mut ssm_frame_info);
    pub fn ssm_frame_free(f: *mut ssm_frame);

    pub fn ssm_adec_open(
        m: *mut ssm_media,
        stream: c_int,
        rate: c_int,
        channels: c_int,
        out: *mut *mut ssm_adec,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_adec_close(d: *mut ssm_adec);
    pub fn ssm_adec_send(d: *mut ssm_adec, p: *const ssm_packet) -> c_int;
    pub fn ssm_adec_receive(d: *mut ssm_adec, out: *mut ssm_audio_chunk) -> c_int;
    pub fn ssm_adec_flush(d: *mut ssm_adec);

    pub fn ssm_spdif_open(
        m: *mut ssm_media,
        stream: c_int,
        dtshd_rate: c_int,
        out: *mut *mut ssm_spdif,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_spdif_close(s: *mut ssm_spdif);
    pub fn ssm_spdif_write(s: *mut ssm_spdif, p: *const ssm_packet, data: *mut *const u8, len: *mut c_int) -> c_int;

    pub fn ssm_sdec_open(
        m: *mut ssm_media,
        stream: c_int,
        out: *mut *mut ssm_sdec,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_sdec_close(d: *mut ssm_sdec);
    pub fn ssm_sdec_header(d: *mut ssm_sdec, len: *mut c_int) -> *const c_char;
    pub fn ssm_sdec_decode(d: *mut ssm_sdec, p: *const ssm_packet, out: *mut ssm_sub_info) -> c_int;
    pub fn ssm_sdec_rect(d: *mut ssm_sdec, index: c_int, out: *mut ssm_sub_rect);
    pub fn ssm_sdec_flush(d: *mut ssm_sdec);

    pub fn ssm_has_encoder(name: *const c_char) -> c_int;
    pub fn ssm_venc_open(o: *const ssm_venc_opts, out: *mut *mut ssm_venc, err: *mut c_char, err_len: usize) -> c_int;
    pub fn ssm_venc_close(e: *mut ssm_venc);
    pub fn ssm_venc_send(e: *mut ssm_venc, data: *const u8, pitch: c_int, format: c_int, pts: i64) -> c_int;
    pub fn ssm_venc_send_yuv(
        e: *mut ssm_venc,
        y: *const u8,
        y_pitch: c_int,
        uv: *const u8,
        uv_pitch: c_int,
        pts: i64,
    ) -> c_int;
    pub fn ssm_venc_receive(e: *mut ssm_venc, out: *mut *mut ssm_packet) -> c_int;

    pub fn ssm_mux_open(
        path: *const c_char,
        format: *const c_char,
        out: *mut *mut ssm_mux,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    pub fn ssm_mux_global_header(m: *mut ssm_mux) -> c_int;
    pub fn ssm_mux_add_video(m: *mut ssm_mux, e: *mut ssm_venc, turns: c_int) -> c_int;
    pub fn ssm_mux_add_copy(m: *mut ssm_mux, src: *mut ssm_media, stream: c_int, index: *mut c_int) -> c_int;
    pub fn ssm_mux_copy_chapters(m: *mut ssm_mux, src: *mut ssm_media, from: f64, to: f64);
    pub fn ssm_mux_start(m: *mut ssm_mux, err: *mut c_char, err_len: usize) -> c_int;
    pub fn ssm_mux_write(m: *mut ssm_mux, index: c_int, p: *const ssm_packet, offset: i64) -> c_int;
    pub fn ssm_mux_finish(m: *mut ssm_mux) -> c_int;
    pub fn ssm_mux_bytes(m: *mut ssm_mux) -> i64;
    pub fn ssm_mux_close(m: *mut ssm_mux);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn structs_match_the_shim() {
        let rust = [
            size_of::<ssm_colour>(),
            size_of::<ssm_hdr>(),
            size_of::<ssm_media_info>(),
            size_of::<ssm_stream_info>(),
            size_of::<ssm_chapter>(),
            size_of::<ssm_packet_info>(),
            size_of::<ssm_pix_desc>(),
            size_of::<ssm_vdec_opts>(),
            size_of::<ssm_vdec_status>(),
            size_of::<ssm_frame_info>(),
            size_of::<ssm_audio_chunk>(),
            size_of::<ssm_sub_info>(),
            size_of::<ssm_sub_rect>(),
            size_of::<ssm_venc_opts>(),
        ];
        for (i, size) in rust.into_iter().enumerate() {
            // SAFETY: a plain query.
            assert_eq!(unsafe { ssm_sizeof(i as c_int) }, size, "struct {i}");
        }
    }
}
