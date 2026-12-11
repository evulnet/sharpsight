/* A flat C API over FFmpeg for sharpsight-media. Rust declares only what's here (opaque
 * handles and these plain structs), never FFmpeg's own structs, so the crate builds against
 * any FFmpeg from 6.1 on: their layout changes between versions, this doesn't.
 *
 * Return codes: SSM_OK (0), SSM_AGAIN / SSM_EOF (positive), or a negative AVERROR. Times are
 * raw timestamps with the time base they're in (tb_num / tb_den); AV_NOPTS_VALUE (INT64_MIN)
 * means unset. Strings handed out are FFmpeg's (static, or owned by the handle they came
 * from) and must be copied before the handle goes. */
#ifndef SSM_SHIM_H
#define SSM_SHIM_H

#include <stddef.h>
#include <stdint.h>

#define SSM_OK 0
#define SSM_AGAIN 1
#define SSM_EOF 2

#define SSM_KIND_VIDEO 0
#define SSM_KIND_AUDIO 1
#define SSM_KIND_SUBTITLE 2
#define SSM_KIND_ATTACHMENT 3
#define SSM_KIND_OTHER 4

/* Disposition bits (ours, not FFmpeg's). */
#define SSM_DISP_DEFAULT 1
#define SSM_DISP_FORCED 2
#define SSM_DISP_HEARING_IMPAIRED 4
#define SSM_DISP_VISUAL_IMPAIRED 8
#define SSM_DISP_COMMENT 16
#define SSM_DISP_ATTACHED_PIC 32

/* Where a video decoder stands with the GPU. */
#define SSM_HW_OFF 0           /* no CUDA context was given */
#define SSM_HW_NO_CUDA 1       /* this FFmpeg was built without CUDA */
#define SSM_HW_NO_CONFIG 2     /* no decoder for this codec can use CUDA */
#define SSM_HW_DEVICE_FAILED 3 /* av_hwdevice_ctx_init failed */
#define SSM_HW_PENDING 4       /* the decoder hasn't picked a format yet */
#define SSM_HW_TRYING 5        /* get_format chose CUDA, and FFmpeg accepted it */
#define SSM_HW_NOT_OFFERED 6   /* the decoder didn't offer CUDA for this stream's format */
#define SSM_HW_INIT_FAILED 7   /* the decoder offered CUDA, but its hwaccel failed to start */

#define SSM_MAX_MESSAGES 12
#define SSM_MESSAGE_LEN 240

typedef struct ssm_media ssm_media;
typedef struct ssm_packet ssm_packet;
typedef struct ssm_vdec ssm_vdec;
typedef struct ssm_frame ssm_frame;
typedef struct ssm_adec ssm_adec;
typedef struct ssm_sdec ssm_sdec;
typedef struct ssm_spdif ssm_spdif;
typedef struct ssm_venc ssm_venc;
typedef struct ssm_mux ssm_mux;

/* Gets every line FFmpeg logs at or below the level set (AV_LOG_* numbers). */
typedef void (*ssm_log_fn)(int level, const char *line);

typedef struct ssm_colour {
    int matrix, primaries, transfer, range, chroma_location;
} ssm_colour;

typedef struct ssm_hdr {
    int has_primaries, has_luminance;
    double primaries[3][2]; /* r, g, b as CIE 1931 x, y */
    double white[2];
    double min_luminance, max_luminance; /* cd/m2 */
    int has_light_level;
    unsigned max_cll, max_fall;
} ssm_hdr;

typedef struct ssm_media_info {
    int64_t duration;   /* AV_TIME_BASE units, or AV_NOPTS_VALUE */
    int64_t start_time; /* likewise */
    int64_t bit_rate;
    int nb_streams, nb_chapters;
    const char *format_name, *format_long_name;
} ssm_media_info;

typedef struct ssm_stream_info {
    int index, kind, codec_id;
    const char *codec_name, *codec_long_name, *profile_name; /* may be null */
    unsigned disposition;
    int tb_num, tb_den;
    int64_t start_time, duration; /* in the stream's time base */
    int64_t bit_rate;

    int width, height, sar_num, sar_den;
    int avg_rate_num, avg_rate_den, r_rate_num, r_rate_den;
    int pix_fmt; /* AVPixelFormat, or -1 */
    ssm_colour colour;
    int field_order; /* AVFieldOrder */
    int has_rotation;
    double rotation; /* degrees clockwise to turn the picture for display */
    ssm_hdr hdr;
    int has_dovi, dovi_profile, dovi_level, dovi_rpu, dovi_el, dovi_bl, dovi_compat_id;
    int has_hdr10plus; /* stream-level HDR10+ side data (frames carry it otherwise) */

    int sample_rate, channels;
    char channel_layout[128];

    int subtitle_bitmap, subtitle_text;
} ssm_stream_info;

typedef struct ssm_chapter {
    double start, end; /* seconds */
    const char *title;
} ssm_chapter;

typedef struct ssm_packet_info {
    int stream, key, size;
    int64_t pts, dts, duration;
    int tb_num, tb_den;
} ssm_packet_info;

/* A pixel format's layout, from its AVPixFmtDescriptor. */
typedef struct ssm_pix_desc {
    const char *name;
    int nb_components, log2_chroma_w, log2_chroma_h;
    int rgb, pal, alpha, big_endian, hwaccel, bitstream, is_float;
    int plane[4], step[4], offset[4], shift[4], depth[4];
} ssm_pix_desc;

typedef struct ssm_vdec_opts {
    void *cuda_ctx; /* CUcontext, or null */
    int videotoolbox; /* without a CUDA context: decode with VideoToolbox (Macs) */
    int extra_hw_frames;
    int threads; /* 0: as many as FFmpeg likes (on the GPU, a few: see SSM_GPU_THREADS) */
} ssm_vdec_opts;

typedef struct ssm_vdec_status {
    int serial; /* changes whenever anything below does */
    int hw_state, device_error;
    int codec_id, profile, sw_pix_fmt, width, height;
    int hw_only; /* the decoder used can't decode on the CPU (FFmpeg's native AV1) */
    int hw_frames; /* frames have come from the GPU's decoder, copied to host memory */
    int nb_messages;
    char messages[SSM_MAX_MESSAGES][SSM_MESSAGE_LEN];
} ssm_vdec_status;

typedef struct ssm_frame_info {
    int format, sw_format, cuda;
    int width, height, crop_left, crop_top;
    int64_t pts, duration;
    int tb_num, tb_den;
    int key, interlaced, top_field_first, repeat_pict;
    int sar_num, sar_den;
    ssm_colour colour;
    ssm_hdr hdr;
    int hdr10plus, dovi;
    uint64_t data[4];
    int linesize[4];
} ssm_frame_info;

typedef struct ssm_audio_chunk {
    const float *samples; /* interleaved; valid until the next call on the decoder */
    int frames;           /* samples per channel */
    int has_pts;
    double pts; /* seconds, of the first sample */
} ssm_audio_chunk;

typedef struct ssm_sub_info {
    int64_t pts; /* AV_TIME_BASE units, or AV_NOPTS_VALUE */
    unsigned start_ms, end_ms;
    int nb_rects;
    int width, height; /* the decoder's canvas, or 0 */
} ssm_sub_info;

typedef struct ssm_sub_rect {
    int bitmap;
    int x, y, w, h, nb_colors;
    const uint8_t *data;
    int linesize;
    const uint32_t *palette; /* 0xAARRGGBB */
    const char *ass;         /* "ReadOrder,Layer,Style,...,Text" */
    const char *text;
} ssm_sub_rect;

/* A video encoder's settings (for export). */
typedef struct ssm_venc_opts {
    const char *codec; /* "hevc_nvenc" */
    int width, height;
    int rate_num, rate_den; /* the frame rate */
    int tb_num, tb_den;     /* the pictures' timestamps' time base */
    int ten_bit;            /* P010, else NV12 */
    int hdr;                /* PQ and BT.2020, else BT.709 */
    int cq;                 /* constant quality (lower is better), or 0 for bitrate */
    int64_t bitrate;        /* bits a second, without cq */
    const char *preset;     /* "p1" (fastest) to "p7" (best) */
    int gop;                /* frames between keyframes, or 0 */
    int global_header;      /* the container wants the codec's headers apart */
} ssm_venc_opts;

#ifdef __cplusplus
extern "C" {
#endif

void ssm_init(ssm_log_fn sink, int level);
void ssm_set_log_level(int level);
const char *ssm_version(void);
void ssm_strerror(int err, char *buf, size_t len);
/* sizeof the structs above, in declaration order from ssm_colour (0) to ssm_venc_opts (13),
 * so Rust's tests can check its declarations match. */
size_t ssm_sizeof(int which);
const char *ssm_codec_name(int codec_id);
const char *ssm_profile_name(int codec_id, int profile);
int ssm_pix_desc_get(int pix_fmt, ssm_pix_desc *out);

int ssm_open(const char *url, ssm_media **out, char *err, size_t err_len);
/* `data` must stay valid until ssm_close. */
int ssm_open_memory(const uint8_t *data, size_t len, const char *name_hint, ssm_media **out, char *err,
                    size_t err_len);
void ssm_close(ssm_media *m);
void ssm_media_get_info(ssm_media *m, ssm_media_info *out);
void ssm_stream_get_info(ssm_media *m, int index, ssm_stream_info *out);
const char *ssm_metadata(ssm_media *m, int stream, const char *key); /* stream -1: the file's */
int ssm_attachment(ssm_media *m, int stream, const uint8_t **data, size_t *len);
void ssm_chapter_get(ssm_media *m, int index, ssm_chapter *out);
int ssm_best_stream(ssm_media *m, int kind, int related);
int ssm_read(ssm_media *m, ssm_packet **out);
int ssm_seek(ssm_media *m, int64_t ts); /* AV_TIME_BASE units */

void ssm_packet_get_info(const ssm_packet *p, ssm_packet_info *out);
void ssm_packet_free(ssm_packet *p);

int ssm_vdec_open(ssm_media *m, int stream, const ssm_vdec_opts *opts, ssm_vdec **out, char *err, size_t err_len);
void ssm_vdec_close(ssm_vdec *d);
int ssm_vdec_send(ssm_vdec *d, const ssm_packet *p); /* p null: end of stream */
int ssm_vdec_receive(ssm_vdec *d, ssm_frame **out);
void ssm_vdec_flush(ssm_vdec *d);
int ssm_vdec_serial(ssm_vdec *d);
void ssm_vdec_get_status(ssm_vdec *d, ssm_vdec_status *out);
/* Replaces the frame's picture with one converted by swscale to `format` (by name). */
int ssm_vdec_convert(ssm_vdec *d, ssm_frame *f, const char *format, int src_full, int dst_full, int dst_matrix);
void ssm_frame_get_info(const ssm_frame *f, ssm_frame_info *out);
void ssm_frame_free(ssm_frame *f);

int ssm_adec_open(ssm_media *m, int stream, int rate, int channels, ssm_adec **out, char *err, size_t err_len);
void ssm_adec_close(ssm_adec *d);
int ssm_adec_send(ssm_adec *d, const ssm_packet *p); /* p null: end of stream */
int ssm_adec_receive(ssm_adec *d, ssm_audio_chunk *out);
void ssm_adec_flush(ssm_adec *d);

/* Wraps one audio stream's packets, undecoded, in IEC 61937 bursts (FFmpeg's spdif muxer), to
 * bitstream to a receiver: little-endian 16-bit words, played as PCM. dtshd_rate: for DTS,
 * the IEC 958 rate to send DTS-HD at (768000 for 192 kHz, 8 channels), or 0 for the core
 * only. */
int ssm_spdif_open(ssm_media *m, int stream, int dtshd_rate, ssm_spdif **out, char *err, size_t err_len);
void ssm_spdif_close(ssm_spdif *s);
/* Wraps a packet. *data and *len are the bytes it made (none, while TrueHD gathers a frame),
 * valid until the next call. */
int ssm_spdif_write(ssm_spdif *s, const ssm_packet *p, const uint8_t **data, int *len);

int ssm_sdec_open(ssm_media *m, int stream, ssm_sdec **out, char *err, size_t err_len);
void ssm_sdec_close(ssm_sdec *d);
const char *ssm_sdec_header(ssm_sdec *d, int *len);
/* Returns 1 with a subtitle (whose rects ssm_sdec_rect reads until the next call), 0 without. */
int ssm_sdec_decode(ssm_sdec *d, const ssm_packet *p, ssm_sub_info *out);
void ssm_sdec_rect(ssm_sdec *d, int index, ssm_sub_rect *out);
void ssm_sdec_flush(ssm_sdec *d);

int ssm_has_encoder(const char *name);
int ssm_venc_open(const ssm_venc_opts *o, ssm_venc **out, char *err, size_t err_len);
void ssm_venc_close(ssm_venc *e);
/* A picture, `format` 0: RGBA, 8 bits; 1: 10-bit RGB, R in the low bits (x2bgr10le); 2:
 * RGBA, 16 bits (rgba64le); converted to the encoder's YUV here. data null: the end. */
int ssm_venc_send(ssm_venc *e, const uint8_t *data, int pitch, int format, int64_t pts);
/* A picture already in the encoder's YUV (NV12, or P010 for 10 bits), its two planes. */
int ssm_venc_send_yuv(ssm_venc *e, const uint8_t *y, int y_pitch, const uint8_t *uv, int uv_pitch, int64_t pts);
int ssm_venc_receive(ssm_venc *e, ssm_packet **out);

int ssm_mux_open(const char *path, const char *format, ssm_mux **out, char *err, size_t err_len);
int ssm_mux_global_header(ssm_mux *m);
/* Returns the stream's index. `turns`: quarter turns clockwise to show it upright. */
int ssm_mux_add_video(ssm_mux *m, ssm_venc *e, int turns);
/* A stream copied from `src`: SSM_OK with its index, or SSM_AGAIN where the container
 * can't hold it. */
int ssm_mux_add_copy(ssm_mux *m, ssm_media *src, int stream, int *index);
/* src's chapters between `from` and `to` (seconds), moved to start at `from`. */
void ssm_mux_copy_chapters(ssm_mux *m, ssm_media *src, double from, double to);
int ssm_mux_start(ssm_mux *m, char *err, size_t err_len);
/* `offset`, in AV_TIME_BASE units, is taken off its timestamps. */
int ssm_mux_write(ssm_mux *m, int index, const ssm_packet *p, int64_t offset);
int ssm_mux_finish(ssm_mux *m);
int64_t ssm_mux_bytes(ssm_mux *m);
void ssm_mux_close(ssm_mux *m);

#ifdef __cplusplus
}
#endif

#endif
