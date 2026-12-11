/* sharpsight-media's C shim over FFmpeg (see shim.h). Built by build.rs with the cc crate
 * against whatever FFmpeg headers it finds, 6.1 or newer. Only public, non-deprecated API is
 * used, so that holds through 8.x. */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

#include <math.h>
#include <stdio.h>
#include <string.h>

/* hwcontext_cuda.h wants cuda.h only for these types; declaring them here means the CUDA
 * toolkit isn't needed to build (FFmpeg's own nv-codec-headers do the same). FFmpeg 9 added
 * the array ones (the shim doesn't use them; they're laid out as in the driver API). */
#ifndef CUDA_VERSION
#define CUDA_VERSION 12000
typedef struct CUctx_st *CUcontext;
typedef struct CUstream_st *CUstream;
typedef struct CUarray_st *CUarray;
typedef struct CUDA_ARRAY3D_DESCRIPTOR_st {
    size_t Width, Height, Depth;
    int Format; /* CUarray_format */
    unsigned int NumChannels, Flags;
} CUDA_ARRAY3D_DESCRIPTOR;
#endif

#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avstring.h>
#include <libavutil/channel_layout.h>
#include <libavutil/display.h>
#include <libavutil/dovi_meta.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mathematics.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>

#include "shim.h"

#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(60, 31, 100) || LIBAVUTIL_VERSION_INT < AV_VERSION_INT(58, 29, 100)
#error "sharpsight-media needs FFmpeg 6.1 or newer"
#endif

#ifdef _MSC_VER
#define SSM_TLS __declspec(thread)
#else
#define SSM_TLS _Thread_local
#endif

/* ---- Locks (for messages logged from FFmpeg's threads) ---- */

#ifdef _WIN32
typedef SRWLOCK ssm_lock;
static void lock_init(ssm_lock *l) { InitializeSRWLock(l); }
static void lock_take(ssm_lock *l) { AcquireSRWLockExclusive(l); }
static void lock_give(ssm_lock *l) { ReleaseSRWLockExclusive(l); }
static void lock_destroy(ssm_lock *l) { (void)l; }
#else
typedef pthread_mutex_t ssm_lock;
static void lock_init(ssm_lock *l) { pthread_mutex_init(l, NULL); }
static void lock_take(ssm_lock *l) { pthread_mutex_lock(l); }
static void lock_give(ssm_lock *l) { pthread_mutex_unlock(l); }
static void lock_destroy(ssm_lock *l) { pthread_mutex_destroy(l); }
#endif

/* ---- Handles ---- */

typedef struct ssm_memory {
    const uint8_t *data;
    size_t len, pos;
} ssm_memory;

struct ssm_media {
    AVFormatContext *fmt;
    AVIOContext *avio; /* ours, for ssm_open_memory */
    ssm_memory mem;
};

struct ssm_packet {
    AVPacket *pkt;
    AVRational tb;
};

struct ssm_frame {
    AVFrame *f;
    AVRational tb;
};

/* Packets kept from the start (or a flush) until the first frame, for a decoder that can
 * only decode on the GPU: if the GPU turns out unable to, they're decoded again on the CPU. */
#define SSM_REPLAY 300
#define SSM_PENDING 32
/* NVDEC takes at most 32 decode surfaces, and FFmpeg asks for the DPB (up to 17 for H.264
 * and HEVC), the extra frames, and one per frame thread: with a thread per core, a 20-core
 * machine asks for too many and cuvidCreateDecoder fails. NVDEC does the decoding anyway,
 * so a few threads (for parsing) are plenty. */
#define SSM_NVDEC_SURFACES 32
#define SSM_MAX_DPB 17
#define SSM_GPU_THREADS 4
/* The fewest extra surfaces worth decoding on the GPU with, for frames the player queues. */
#define SSM_FEWEST_EXTRA 3
#define SSM_VDEC_MAGIC 0x5353564Du

struct ssm_vdec {
    uint32_t magic; /* first: the log callback checks it through AVCodecContext.opaque */
    AVCodecContext *ctx;
    AVCodecParameters *par;
    AVRational tb;
    const AVCodec *sw_codec;
    AVBufferRef *device;
    int hw_ok, threads, extra_hw_frames;
    enum AVHWDeviceType hw_type; /* CUDA, or VideoToolbox on Macs */
    enum AVPixelFormat hw_fmt;
    int ctx_threads; /* the thread count the open context was given */
    /* After NVDEC refused the surfaces FFmpeg asked for: the GPU tried again with one
     * thread (no frame threads, each of which takes a surface), and this many extra frames. */
    int fewer_surfaces;

    ssm_lock lock; /* guards what follows */
    int serial, hw_state, device_error, returned_cuda, capturing;
    int hw_frames; /* a frame has come out of the GPU's decoder (and been copied out) */
    int sw_pix_fmt, profile, width, height;
    int nb_messages;
    char messages[SSM_MAX_MESSAGES][SSM_MESSAGE_LEN];

    AVPacket *replay[SSM_REPLAY];
    int nb_replay, replaying, eof_sent;
    AVFrame *pending[SSM_PENDING];
    int nb_pending;

    struct SwsContext *sws;
    int sws_key[7];
};

struct ssm_adec {
    AVCodecContext *ctx;
    AVRational tb;
    SwrContext *swr;
    int out_rate, out_channels;
    AVChannelLayout in_layout;
    int in_rate, in_format;
    AVFrame *frame;
    float *buf;
    int cap;
    int drained, has_next;
    double next_pts;
};

struct ssm_sdec {
    AVCodecContext *ctx;
    AVSubtitle sub;
    int has_sub;
};

/* ---- Logging ---- */

static ssm_log_fn g_sink;
static int g_level = AV_LOG_WARNING;
static SSM_TLS int tls_prefix = 1;
/* The decoder whose call is running on this thread: messages from objects that don't lead
 * back to a codec context (the CUDA device and frames contexts) are put down to it. */
static SSM_TLS ssm_vdec *tls_vdec;

static void bump(ssm_vdec *d) { d->serial++; }

static void trim(char *s) {
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ')) s[--n] = 0;
}

static ssm_vdec *log_owner(void *avcl) {
    if (avcl) {
        const AVClass *cls = *(const AVClass **)avcl;
        if (cls && cls->class_name && !strcmp(cls->class_name, "AVCodecContext")) {
            /* Frame threads' copies of the context keep its opaque, so this finds the
             * decoder from any of them. Only sharpsight-media opens codecs in this process,
             * and its audio and subtitle decoders leave opaque null. */
            ssm_vdec *d = ((AVCodecContext *)avcl)->opaque;
            return d && d->magic == SSM_VDEC_MAGIC ? d : NULL;
        }
    }
    return tls_vdec;
}

static void capture(ssm_vdec *d, const char *fmt, va_list vl) {
    char line[SSM_MESSAGE_LEN];
    vsnprintf(line, sizeof line, fmt, vl);
    trim(line);
    if (!line[0]) return;
    lock_take(&d->lock);
    if (d->capturing && d->nb_messages < SSM_MAX_MESSAGES) av_strlcpy(d->messages[d->nb_messages++], line, SSM_MESSAGE_LEN);
    lock_give(&d->lock);
}

static void log_callback(void *avcl, int level, const char *fmt, va_list vl) {
    level &= 0xff;
    if (level <= AV_LOG_WARNING) {
        ssm_vdec *d = log_owner(avcl);
        if (d) {
            va_list copy;
            va_copy(copy, vl);
            capture(d, fmt, copy);
            va_end(copy);
        }
    }
    if (level > g_level || !g_sink) return;
    char line[1024];
    va_list copy;
    va_copy(copy, vl);
    av_log_format_line2(avcl, level, fmt, copy, line, sizeof line, &tls_prefix);
    va_end(copy);
    trim(line);
    if (line[0]) g_sink(level, line);
}

void ssm_init(ssm_log_fn sink, int level) {
    g_sink = sink;
    g_level = level;
    av_log_set_callback(log_callback);
}

void ssm_set_log_level(int level) { g_level = level; }

const char *ssm_version(void) { return av_version_info(); }

void ssm_strerror(int err, char *buf, size_t len) {
    if (av_strerror(err, buf, len) < 0) snprintf(buf, len, "error %d", err);
}

static void set_err(char *err, size_t len, const char *what, int ret) {
    char msg[AV_ERROR_MAX_STRING_SIZE];
    ssm_strerror(ret, msg, sizeof msg);
    snprintf(err, len, "%s: %s", what, msg);
}

size_t ssm_sizeof(int which) {
    switch (which) {
    case 0: return sizeof(ssm_colour);
    case 1: return sizeof(ssm_hdr);
    case 2: return sizeof(ssm_media_info);
    case 3: return sizeof(ssm_stream_info);
    case 4: return sizeof(ssm_chapter);
    case 5: return sizeof(ssm_packet_info);
    case 6: return sizeof(ssm_pix_desc);
    case 7: return sizeof(ssm_vdec_opts);
    case 8: return sizeof(ssm_vdec_status);
    case 9: return sizeof(ssm_frame_info);
    case 10: return sizeof(ssm_audio_chunk);
    case 11: return sizeof(ssm_sub_info);
    case 12: return sizeof(ssm_sub_rect);
    case 13: return sizeof(ssm_venc_opts);
    default: return 0;
    }
}

const char *ssm_codec_name(int codec_id) { return avcodec_get_name((enum AVCodecID)codec_id); }

const char *ssm_profile_name(int codec_id, int profile) {
    return avcodec_profile_name((enum AVCodecID)codec_id, profile);
}

int ssm_pix_desc_get(int pix_fmt, ssm_pix_desc *out) {
    memset(out, 0, sizeof *out);
    const AVPixFmtDescriptor *d = av_pix_fmt_desc_get((enum AVPixelFormat)pix_fmt);
    if (!d) return AVERROR(EINVAL);
    out->name = d->name;
    out->nb_components = d->nb_components;
    out->log2_chroma_w = d->log2_chroma_w;
    out->log2_chroma_h = d->log2_chroma_h;
    out->rgb = !!(d->flags & AV_PIX_FMT_FLAG_RGB);
    out->pal = !!(d->flags & AV_PIX_FMT_FLAG_PAL);
    out->alpha = !!(d->flags & AV_PIX_FMT_FLAG_ALPHA);
    out->big_endian = !!(d->flags & AV_PIX_FMT_FLAG_BE);
    out->hwaccel = !!(d->flags & AV_PIX_FMT_FLAG_HWACCEL);
    out->bitstream = !!(d->flags & AV_PIX_FMT_FLAG_BITSTREAM);
    out->is_float = !!(d->flags & AV_PIX_FMT_FLAG_FLOAT);
    for (int i = 0; i < 4; i++) {
        out->plane[i] = d->comp[i].plane;
        out->step[i] = d->comp[i].step;
        out->offset[i] = d->comp[i].offset;
        out->shift[i] = d->comp[i].shift;
        out->depth[i] = d->comp[i].depth;
    }
    return 0;
}

/* ---- Opening ---- */

static int mem_read(void *opaque, uint8_t *buf, int size) {
    ssm_memory *m = opaque;
    if (m->pos >= m->len) return AVERROR_EOF;
    size_t n = m->len - m->pos;
    if (n > (size_t)size) n = (size_t)size;
    memcpy(buf, m->data + m->pos, n);
    m->pos += n;
    return (int)n;
}

static int64_t mem_seek(void *opaque, int64_t offset, int whence) {
    ssm_memory *m = opaque;
    if (whence & AVSEEK_SIZE) return (int64_t)m->len;
    whence &= ~AVSEEK_FORCE;
    int64_t base = whence == SEEK_CUR ? (int64_t)m->pos : whence == SEEK_END ? (int64_t)m->len : 0;
    int64_t pos = base + offset;
    if (pos < 0 || pos > (int64_t)m->len) return AVERROR(EINVAL);
    m->pos = (size_t)pos;
    return pos;
}

static int finish_open(ssm_media *m, ssm_media **out, char *err, size_t err_len) {
    int ret = avformat_find_stream_info(m->fmt, NULL);
    if (ret < 0) {
        set_err(err, err_len, "couldn't read the streams' parameters", ret);
        ssm_close(m);
        return ret;
    }
    *out = m;
    return 0;
}

int ssm_open(const char *url, ssm_media **out, char *err, size_t err_len) {
    ssm_media *m = av_mallocz(sizeof *m);
    if (!m) return AVERROR(ENOMEM);
    int ret = avformat_open_input(&m->fmt, url, NULL, NULL);
    if (ret < 0) {
        set_err(err, err_len, "couldn't open it", ret);
        av_free(m);
        return ret;
    }
    return finish_open(m, out, err, err_len);
}

int ssm_open_memory(const uint8_t *data, size_t len, const char *name_hint, ssm_media **out, char *err,
                    size_t err_len) {
    ssm_media *m = av_mallocz(sizeof *m);
    if (!m) return AVERROR(ENOMEM);
    m->mem.data = data;
    m->mem.len = len;
    const int size = 32768;
    uint8_t *buf = av_malloc(size);
    m->fmt = avformat_alloc_context();
    m->avio = buf ? avio_alloc_context(buf, size, 0, &m->mem, mem_read, NULL, mem_seek) : NULL;
    if (!m->fmt || !m->avio) {
        if (!m->avio) av_free(buf);
        ssm_close(m);
        return AVERROR(ENOMEM);
    }
    m->fmt->pb = m->avio;
    m->fmt->flags |= AVFMT_FLAG_CUSTOM_IO;
    /* The name's only a hint for probing (its extension counts). */
    int ret = avformat_open_input(&m->fmt, name_hint ? name_hint : "", NULL, NULL);
    if (ret < 0) {
        /* avformat_open_input freed the format context. */
        set_err(err, err_len, "couldn't open it", ret);
        ssm_close(m);
        return ret;
    }
    return finish_open(m, out, err, err_len);
}

void ssm_close(ssm_media *m) {
    if (!m) return;
    avformat_close_input(&m->fmt);
    if (m->avio) {
        av_freep(&m->avio->buffer);
        avio_context_free(&m->avio);
    }
    av_free(m);
}

/* ---- What's in it ---- */

void ssm_media_get_info(ssm_media *m, ssm_media_info *out) {
    memset(out, 0, sizeof *out);
    out->duration = m->fmt->duration;
    out->start_time = m->fmt->start_time;
    out->bit_rate = m->fmt->bit_rate;
    out->nb_streams = (int)m->fmt->nb_streams;
    out->nb_chapters = (int)m->fmt->nb_chapters;
    out->format_name = m->fmt->iformat->name;
    out->format_long_name = m->fmt->iformat->long_name;
}

static const AVPacketSideData *side_data(const AVCodecParameters *par, enum AVPacketSideDataType type) {
    return av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, type);
}

static double q(AVRational r) { return r.den ? av_q2d(r) : 0.0; }

static void mastering(const AVMasteringDisplayMetadata *md, ssm_hdr *out) {
    out->has_primaries = md->has_primaries;
    out->has_luminance = md->has_luminance;
    for (int i = 0; i < 3; i++) {
        out->primaries[i][0] = q(md->display_primaries[i][0]);
        out->primaries[i][1] = q(md->display_primaries[i][1]);
    }
    out->white[0] = q(md->white_point[0]);
    out->white[1] = q(md->white_point[1]);
    out->min_luminance = q(md->min_luminance);
    out->max_luminance = q(md->max_luminance);
}

static int kind_of(enum AVMediaType t) {
    switch (t) {
    case AVMEDIA_TYPE_VIDEO: return SSM_KIND_VIDEO;
    case AVMEDIA_TYPE_AUDIO: return SSM_KIND_AUDIO;
    case AVMEDIA_TYPE_SUBTITLE: return SSM_KIND_SUBTITLE;
    case AVMEDIA_TYPE_ATTACHMENT: return SSM_KIND_ATTACHMENT;
    default: return SSM_KIND_OTHER;
    }
}

void ssm_stream_get_info(ssm_media *m, int index, ssm_stream_info *out) {
    memset(out, 0, sizeof *out);
    const AVStream *st = m->fmt->streams[index];
    const AVCodecParameters *par = st->codecpar;
    const AVCodecDescriptor *desc = avcodec_descriptor_get(par->codec_id);
    out->index = index;
    out->kind = kind_of(par->codec_type);
    out->codec_id = par->codec_id;
    out->codec_name = avcodec_get_name(par->codec_id);
    out->codec_long_name = desc ? desc->long_name : NULL;
    out->profile_name = avcodec_profile_name(par->codec_id, par->profile);
    int disp = st->disposition;
    out->disposition = (disp & AV_DISPOSITION_DEFAULT ? SSM_DISP_DEFAULT : 0) |
                       (disp & AV_DISPOSITION_FORCED ? SSM_DISP_FORCED : 0) |
                       (disp & AV_DISPOSITION_HEARING_IMPAIRED ? SSM_DISP_HEARING_IMPAIRED : 0) |
                       (disp & AV_DISPOSITION_VISUAL_IMPAIRED ? SSM_DISP_VISUAL_IMPAIRED : 0) |
                       (disp & AV_DISPOSITION_COMMENT ? SSM_DISP_COMMENT : 0) |
                       (disp & AV_DISPOSITION_ATTACHED_PIC ? SSM_DISP_ATTACHED_PIC : 0);
    out->tb_num = st->time_base.num;
    out->tb_den = st->time_base.den;
    out->start_time = st->start_time;
    out->duration = st->duration;
    out->bit_rate = par->bit_rate;

    if (par->codec_type == AVMEDIA_TYPE_VIDEO) {
        out->width = par->width;
        out->height = par->height;
        AVRational sar = st->sample_aspect_ratio.num ? st->sample_aspect_ratio : par->sample_aspect_ratio;
        out->sar_num = sar.num;
        out->sar_den = sar.den;
        out->avg_rate_num = st->avg_frame_rate.num;
        out->avg_rate_den = st->avg_frame_rate.den;
        out->r_rate_num = st->r_frame_rate.num;
        out->r_rate_den = st->r_frame_rate.den;
        out->pix_fmt = par->format;
        out->colour.matrix = par->color_space;
        out->colour.primaries = par->color_primaries;
        out->colour.transfer = par->color_trc;
        out->colour.range = par->color_range;
        out->colour.chroma_location = par->chroma_location;
        out->field_order = par->field_order;

        const AVPacketSideData *sd = side_data(par, AV_PKT_DATA_DISPLAYMATRIX);
        if (sd && sd->size >= 9 * sizeof(int32_t)) {
            double ccw = av_display_rotation_get((const int32_t *)sd->data);
            if (!isnan(ccw)) {
                double cw = -round(ccw);
                cw -= 360 * floor(cw / 360 + 0.9 / 360);
                out->has_rotation = 1;
                out->rotation = cw;
            }
        }
        sd = side_data(par, AV_PKT_DATA_MASTERING_DISPLAY_METADATA);
        if (sd && sd->size >= sizeof(AVMasteringDisplayMetadata))
            mastering((const AVMasteringDisplayMetadata *)sd->data, &out->hdr);
        sd = side_data(par, AV_PKT_DATA_CONTENT_LIGHT_LEVEL);
        if (sd && sd->size >= sizeof(AVContentLightMetadata)) {
            const AVContentLightMetadata *cll = (const AVContentLightMetadata *)sd->data;
            out->hdr.has_light_level = 1;
            out->hdr.max_cll = cll->MaxCLL;
            out->hdr.max_fall = cll->MaxFALL;
        }
        sd = side_data(par, AV_PKT_DATA_DOVI_CONF);
        if (sd && sd->size >= 8) {
            const AVDOVIDecoderConfigurationRecord *dv = (const AVDOVIDecoderConfigurationRecord *)sd->data;
            out->has_dovi = 1;
            out->dovi_profile = dv->dv_profile;
            out->dovi_level = dv->dv_level;
            out->dovi_rpu = dv->rpu_present_flag;
            out->dovi_el = dv->el_present_flag;
            out->dovi_bl = dv->bl_present_flag;
            out->dovi_compat_id = dv->dv_bl_signal_compatibility_id;
        }
        out->has_hdr10plus = side_data(par, AV_PKT_DATA_DYNAMIC_HDR10_PLUS) != NULL;
    } else if (par->codec_type == AVMEDIA_TYPE_AUDIO) {
        out->sample_rate = par->sample_rate;
        out->channels = par->ch_layout.nb_channels;
        if (av_channel_layout_describe(&par->ch_layout, out->channel_layout, sizeof out->channel_layout) < 0)
            out->channel_layout[0] = 0;
    } else if (par->codec_type == AVMEDIA_TYPE_SUBTITLE) {
        out->width = par->width;
        out->height = par->height;
        out->subtitle_bitmap = desc && (desc->props & AV_CODEC_PROP_BITMAP_SUB);
        out->subtitle_text = desc && (desc->props & AV_CODEC_PROP_TEXT_SUB);
    }
}

const char *ssm_metadata(ssm_media *m, int stream, const char *key) {
    AVDictionary *dict = stream < 0 ? m->fmt->metadata : m->fmt->streams[stream]->metadata;
    const AVDictionaryEntry *e = av_dict_get(dict, key, NULL, 0);
    return e ? e->value : NULL;
}

int ssm_attachment(ssm_media *m, int stream, const uint8_t **data, size_t *len) {
    const AVCodecParameters *par = m->fmt->streams[stream]->codecpar;
    if (par->codec_type != AVMEDIA_TYPE_ATTACHMENT || !par->extradata) return 0;
    *data = par->extradata;
    *len = (size_t)par->extradata_size;
    return 1;
}

void ssm_chapter_get(ssm_media *m, int index, ssm_chapter *out) {
    const AVChapter *c = m->fmt->chapters[index];
    out->start = c->start * q(c->time_base);
    out->end = c->end * q(c->time_base);
    const AVDictionaryEntry *e = av_dict_get(c->metadata, "title", NULL, 0);
    out->title = e ? e->value : NULL;
}

int ssm_best_stream(ssm_media *m, int kind, int related) {
    enum AVMediaType t = kind == SSM_KIND_VIDEO      ? AVMEDIA_TYPE_VIDEO
                         : kind == SSM_KIND_AUDIO    ? AVMEDIA_TYPE_AUDIO
                         : kind == SSM_KIND_SUBTITLE ? AVMEDIA_TYPE_SUBTITLE
                                                     : AVMEDIA_TYPE_UNKNOWN;
    if (t == AVMEDIA_TYPE_UNKNOWN) return -1;
    int ret = av_find_best_stream(m->fmt, t, -1, related, NULL, 0);
    return ret < 0 ? -1 : ret;
}

/* ---- Reading and seeking ---- */

int ssm_read(ssm_media *m, ssm_packet **out) {
    AVPacket *pkt = av_packet_alloc();
    if (!pkt) return AVERROR(ENOMEM);
    int ret = av_read_frame(m->fmt, pkt);
    if (ret < 0) {
        av_packet_free(&pkt);
        if (ret == AVERROR(EAGAIN)) return SSM_AGAIN;
        if (ret == AVERROR_EOF || (m->fmt->pb && avio_feof(m->fmt->pb))) return SSM_EOF;
        return ret;
    }
    ssm_packet *p = av_mallocz(sizeof *p);
    if (!p) {
        av_packet_free(&pkt);
        return AVERROR(ENOMEM);
    }
    p->pkt = pkt;
    p->tb = m->fmt->streams[pkt->stream_index]->time_base;
    *out = p;
    return 0;
}

int ssm_seek(ssm_media *m, int64_t ts) {
    /* To the very start: by bytes where the format allows (timestamp seeking in MPEG-TS
     * can land on a later keyframe than the first). */
    int64_t first = m->fmt->start_time == AV_NOPTS_VALUE ? 0 : m->fmt->start_time;
    if (ts <= first + 1000 && !(m->fmt->iformat->flags & AVFMT_NO_BYTE_SEEK) &&
        (m->fmt->iformat->flags & AVFMT_TS_DISCONT) &&
        av_seek_frame(m->fmt, -1, 0, AVSEEK_FLAG_BYTE) >= 0)
        return 0;
    /* At or before ts, so decoding forward from there reaches it. */
    int ret = avformat_seek_file(m->fmt, -1, INT64_MIN, ts, ts, 0);
    if (ret < 0) ret = av_seek_frame(m->fmt, -1, ts, AVSEEK_FLAG_BACKWARD);
    /* Nothing at or before it (a time before a subtitle file's first event): the first
     * thing after will do. */
    if (ret < 0) ret = avformat_seek_file(m->fmt, -1, INT64_MIN, ts, INT64_MAX, 0);
    return ret < 0 ? ret : 0;
}

void ssm_packet_get_info(const ssm_packet *p, ssm_packet_info *out) {
    out->stream = p->pkt->stream_index;
    out->key = !!(p->pkt->flags & AV_PKT_FLAG_KEY);
    out->size = p->pkt->size;
    out->pts = p->pkt->pts;
    out->dts = p->pkt->dts;
    out->duration = p->pkt->duration;
    out->tb_num = p->tb.num;
    out->tb_den = p->tb.den;
}

void ssm_packet_free(ssm_packet *p) {
    if (!p) return;
    av_packet_free(&p->pkt);
    av_free(p);
}

/* ---- Video ---- */

static int has_hw_config(const AVCodec *codec, enum AVHWDeviceType type) {
    if (!codec || (codec->capabilities & AV_CODEC_CAP_HARDWARE)) return 0;
    for (int i = 0;; i++) {
        const AVCodecHWConfig *c = avcodec_get_hw_config(codec, i);
        if (!c) return 0;
        if (c->device_type == type && (c->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX))
            return 1;
    }
}

/* The default decoder if it can use the device, or else another one for the codec that can
 * (for AV1, the default is libdav1d, which can't, while FFmpeg's native decoder can). */
static const AVCodec *hw_decoder(enum AVCodecID id, const AVCodec *preferred, enum AVHWDeviceType type) {
    if (has_hw_config(preferred, type)) return preferred;
    void *it = NULL;
    const AVCodec *c;
    while ((c = av_codec_iterate(&it)))
        if (c->id == id && av_codec_is_decoder(c) && has_hw_config(c, type)) return c;
    return NULL;
}

static int ffmpeg_has(enum AVHWDeviceType type) {
    enum AVHWDeviceType t = AV_HWDEVICE_TYPE_NONE;
    while ((t = av_hwdevice_iterate_types(t)) != AV_HWDEVICE_TYPE_NONE)
        if (t == type) return 1;
    return 0;
}

static void set_state(ssm_vdec *d, int state) {
    if (d->hw_state != state) {
        d->hw_state = state;
        bump(d);
    }
}

static enum AVPixelFormat get_format(AVCodecContext *c, const enum AVPixelFormat *fmts) {
    ssm_vdec *d = c->opaque;
    int cuda = 0;
    enum AVPixelFormat sw = AV_PIX_FMT_NONE;
    for (const enum AVPixelFormat *p = fmts; *p != AV_PIX_FMT_NONE; p++) {
        const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(*p);
        if (*p == d->hw_fmt)
            cuda = 1;
        else if (sw == AV_PIX_FMT_NONE && desc && !(desc->flags & AV_PIX_FMT_FLAG_HWACCEL))
            sw = *p;
    }
    lock_take(&d->lock);
    d->sw_pix_fmt = c->sw_pix_fmt;
    d->profile = c->profile;
    d->width = c->width;
    d->height = c->height;
    if (d->hw_ok && cuda) {
        /* A new attempt: what was logged before it is beside the point. */
        d->returned_cuda = 1;
        d->capturing = 1;
        d->nb_messages = 0;
        set_state(d, SSM_HW_TRYING);
        bump(d);
        lock_give(&d->lock);
        return d->hw_fmt;
    }
    if (d->hw_ok) {
        /* FFmpeg asks again, without CUDA, when the hwaccel it chose failed to start. */
        set_state(d, d->returned_cuda ? SSM_HW_INIT_FAILED : SSM_HW_NOT_OFFERED);
        d->capturing = 0;
        bump(d);
    }
    d->returned_cuda = 0;
    lock_give(&d->lock);
    return sw;
}

static int open_context(ssm_vdec *d, const AVCodec *codec, int hw) {
    AVCodecContext *c = avcodec_alloc_context3(codec);
    if (!c) return AVERROR(ENOMEM);
    int ret = avcodec_parameters_to_context(c, d->par);
    if (ret < 0) {
        avcodec_free_context(&c);
        return ret;
    }
    c->pkt_timebase = d->tb;
    c->opaque = d;
    c->thread_count = d->threads;
    if (hw && !d->threads && d->hw_type == AV_HWDEVICE_TYPE_CUDA && d->fewer_surfaces) {
        c->thread_count = 1;
    } else if (hw && !d->threads && d->hw_type == AV_HWDEVICE_TYPE_CUDA) {
        int room = SSM_NVDEC_SURFACES - SSM_MAX_DPB - d->extra_hw_frames;
        c->thread_count = room < 1 ? 1 : room > SSM_GPU_THREADS ? SSM_GPU_THREADS : room;
    } else if (hw && !d->threads) {
        /* VideoToolbox decodes; the threads only parse. */
        c->thread_count = SSM_GPU_THREADS;
    }
    d->ctx_threads = c->thread_count;
    /* Cropping is applied when frames come out: exactly (not to an alignment), and for
     * CUDA frames by offsetting the planes, which FFmpeg won't do. */
    c->apply_cropping = 0;
    if (hw) {
        c->get_format = get_format;
        c->hw_device_ctx = av_buffer_ref(d->device);
        c->extra_hw_frames = d->extra_hw_frames;
    }
    tls_vdec = d;
    ret = avcodec_open2(c, codec, NULL);
    tls_vdec = NULL;
    if (ret < 0) {
        avcodec_free_context(&c);
        return ret;
    }
    d->ctx = c;
    return 0;
}

static int make_device(void *cuda_ctx, enum AVHWDeviceType type, AVBufferRef **out) {
    if (type != AV_HWDEVICE_TYPE_CUDA) return av_hwdevice_ctx_create(out, type, NULL, NULL, 0);
    AVBufferRef *ref = av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_CUDA);
    if (!ref) return AVERROR(ENOMEM);
    AVHWDeviceContext *dc = (AVHWDeviceContext *)ref->data;
    AVCUDADeviceContext *cu = dc->hwctx;
    /* The caller's context (the device's primary one), so frames land where the rest of the
     * pipeline reads them. FFmpeg doesn't destroy a context it was given. */
    cu->cuda_ctx = (CUcontext)cuda_ctx;
    int ret = av_hwdevice_ctx_init(ref);
    if (ret < 0) {
        av_buffer_unref(&ref);
        return ret;
    }
    *out = ref;
    return 0;
}

static void free_replay(ssm_vdec *d) {
    for (int i = 0; i < d->nb_replay; i++) av_packet_free(&d->replay[i]);
    d->nb_replay = 0;
}

static void free_pending(ssm_vdec *d) {
    for (int i = 0; i < d->nb_pending; i++) av_frame_free(&d->pending[i]);
    d->nb_pending = 0;
}

/* Whether, if the GPU fails, the decoder should be opened again for the CPU: when it's a
 * GPU-only one (AV1's native decoder), or has fewer threads than the CPU would want. */
static int could_reopen(const ssm_vdec *d) {
    return d->hw_ok && d->ctx && d->sw_codec && (d->ctx->codec != d->sw_codec || d->ctx_threads != d->threads);
}

int ssm_vdec_open(ssm_media *m, int stream, const ssm_vdec_opts *opts, ssm_vdec **out, char *err, size_t err_len) {
    const AVStream *st = m->fmt->streams[stream];
    const AVCodec *sw = avcodec_find_decoder(st->codecpar->codec_id);
    ssm_vdec *d = av_mallocz(sizeof *d);
    if (!d) return AVERROR(ENOMEM);
    d->magic = SSM_VDEC_MAGIC;
    lock_init(&d->lock);
    d->par = avcodec_parameters_alloc();
    if (!d->par || avcodec_parameters_copy(d->par, st->codecpar) < 0) {
        ssm_vdec_close(d);
        return AVERROR(ENOMEM);
    }
    d->tb = st->time_base;
    d->sw_codec = sw;
    d->threads = opts->threads;
    d->extra_hw_frames = opts->extra_hw_frames;
    d->sw_pix_fmt = st->codecpar->format;
    d->profile = st->codecpar->profile;
    d->width = st->codecpar->width;
    d->height = st->codecpar->height;

    const AVCodec *codec = sw;
    d->hw_state = SSM_HW_OFF;
    d->hw_type = opts->cuda_ctx ? AV_HWDEVICE_TYPE_CUDA : AV_HWDEVICE_TYPE_VIDEOTOOLBOX;
    d->hw_fmt = opts->cuda_ctx ? AV_PIX_FMT_CUDA : AV_PIX_FMT_VIDEOTOOLBOX;
    if (opts->cuda_ctx || opts->videotoolbox) {
        const AVCodec *hw = NULL;
        if (!ffmpeg_has(d->hw_type))
            d->hw_state = SSM_HW_NO_CUDA;
        else if (!(hw = hw_decoder(st->codecpar->codec_id, sw, d->hw_type)))
            d->hw_state = SSM_HW_NO_CONFIG;
        else {
            d->capturing = 1;
            tls_vdec = d;
            int ret = make_device(opts->cuda_ctx, d->hw_type, &d->device);
            tls_vdec = NULL;
            if (ret < 0) {
                d->hw_state = SSM_HW_DEVICE_FAILED;
                d->device_error = ret;
                d->capturing = 0;
            } else {
                d->hw_state = SSM_HW_PENDING;
                d->hw_ok = 1;
                d->nb_messages = 0;
                codec = hw;
            }
        }
    }
    if (!codec) {
        snprintf(err, err_len, "FFmpeg has no decoder for %s", avcodec_get_name(st->codecpar->codec_id));
        ssm_vdec_close(d);
        return AVERROR_DECODER_NOT_FOUND;
    }
    int ret = open_context(d, codec, d->hw_ok);
    if (ret < 0 && codec != sw && sw) {
        /* The GPU-only decoder wouldn't open: decode on the CPU, saying why. */
        d->hw_ok = 0;
        d->hw_state = SSM_HW_INIT_FAILED;
        codec = sw;
        ret = open_context(d, codec, 0);
    }
    if (ret < 0) {
        set_err(err, err_len, "couldn't open the decoder", ret);
        ssm_vdec_close(d);
        return ret;
    }
    d->replaying = could_reopen(d);
    *out = d;
    return 0;
}

void ssm_vdec_close(ssm_vdec *d) {
    if (!d) return;
    avcodec_free_context(&d->ctx);
    avcodec_parameters_free(&d->par);
    av_buffer_unref(&d->device);
    free_replay(d);
    free_pending(d);
    sws_freeContext(d->sws);
    lock_destroy(&d->lock);
    d->magic = 0;
    av_free(d);
}

/* Sends a packet. If the decoder has frames to hand out first, they're kept for
 * ssm_vdec_receive, so a send never has to be retried. */
static int send_keeping(ssm_vdec *d, const AVPacket *pkt) {
    for (;;) {
        int ret = avcodec_send_packet(d->ctx, pkt);
        if (ret != AVERROR(EAGAIN)) return ret;
        AVFrame *f = av_frame_alloc();
        if (!f) return AVERROR(ENOMEM);
        ret = avcodec_receive_frame(d->ctx, f);
        if (ret < 0 || d->nb_pending == SSM_PENDING) {
            av_frame_free(&f);
            if (ret < 0) return ret;
        } else {
            d->pending[d->nb_pending++] = f;
        }
    }
}

/* How many decode surfaces FFmpeg asked NVDEC for, when it said that was too many ("Using
 * more than 32 (36) decode surfaces might cause nvdec to fail."), or 0. Under the lock. */
static int surfaces_asked(const ssm_vdec *d) {
    for (int i = 0; i < d->nb_messages; i++) {
        const char *m = d->messages[i], *p = strchr(m, '(');
        if (p && strstr(m, "decode surfaces")) return atoi(p + 1);
    }
    return 0;
}

/* Sends the packets kept again, to a decoder just opened. */
static void replay_kept(ssm_vdec *d) {
    for (int i = 0; i < d->nb_replay; i++) send_keeping(d, d->replay[i]);
    if (d->eof_sent) send_keeping(d, NULL);
}

/* When the GPU turned out unable to decode the stream: if NVDEC only refused the number of
 * surfaces, the GPU again with fewer, from the packets kept; otherwise, with a decoder that
 * can only use the GPU (or that has fewer threads than the CPU wants), the CPU's. */
static int reopen_if_stuck(ssm_vdec *d) {
    lock_take(&d->lock);
    int failed = d->hw_state == SSM_HW_INIT_FAILED || d->hw_state == SSM_HW_NOT_OFFERED;
    int asked = d->hw_state == SSM_HW_INIT_FAILED ? surfaces_asked(d) : 0;
    lock_give(&d->lock);
    if (!failed || !could_reopen(d)) return 0;
    /* FFmpeg asks for the stream's references and reordering, 2 more, the extra frames, and
     * one per frame thread. Without frame threads (NVDEC decodes; the thread only parses),
     * and with fewer extra frames if that's still too many (but enough to queue a few). */
    if (asked > SSM_NVDEC_SURFACES && !d->fewer_surfaces && d->replaying && d->hw_type == AV_HWDEVICE_TYPE_CUDA) {
        int frame_threads = d->ctx->active_thread_type & FF_THREAD_FRAME ? d->ctx->thread_count : 0;
        int over = asked - frame_threads - SSM_NVDEC_SURFACES;
        int extra = over > 0 ? d->extra_hw_frames - over : d->extra_hw_frames;
        if (extra >= SSM_FEWEST_EXTRA) {
            const AVCodec *codec = d->ctx->codec;
            avcodec_free_context(&d->ctx);
            free_pending(d);
            d->fewer_surfaces = 1;
            d->extra_hw_frames = extra;
            int ret = open_context(d, codec, 1);
            if (ret < 0) return ret;
            lock_take(&d->lock);
            set_state(d, SSM_HW_PENDING);
            bump(d);
            lock_give(&d->lock);
            /* The packets stay kept: if this fails too, the CPU starts from them. */
            replay_kept(d);
            return 1;
        }
    }
    /* The same decoder can go on without the GPU itself; it's only worth starting again
     * (with all its threads) if no frame has gone out yet, so nothing is decoded twice. */
    if (d->ctx->codec == d->sw_codec && !d->replaying) return 0;
    avcodec_free_context(&d->ctx);
    free_pending(d);
    d->hw_ok = 0;
    int ret = open_context(d, d->sw_codec, 0);
    if (ret < 0) return ret;
    lock_take(&d->lock);
    bump(d);
    lock_give(&d->lock);
    replay_kept(d);
    free_replay(d);
    d->replaying = 0;
    return 1;
}

static int code(int ret) {
    if (ret == AVERROR(EAGAIN)) return SSM_AGAIN;
    if (ret == AVERROR_EOF) return SSM_EOF;
    return ret;
}

int ssm_vdec_send(ssm_vdec *d, const ssm_packet *p) {
    const AVPacket *pkt = p ? p->pkt : NULL;
    if (d->replaying) {
        if (!pkt)
            d->eof_sent = 1;
        else if (d->nb_replay < SSM_REPLAY) {
            AVPacket *copy = av_packet_clone(pkt);
            if (copy) d->replay[d->nb_replay++] = copy;
        } else {
            /* Too long without a frame to keep it all: give up on starting again. */
            free_replay(d);
            d->replaying = 0;
        }
    }
    tls_vdec = d;
    int ret = send_keeping(d, pkt);
    tls_vdec = NULL;
    int reopened = reopen_if_stuck(d);
    if (reopened < 0) return reopened;
    if (reopened) return SSM_OK; /* this packet was among those sent again */
    if (!pkt && ret == AVERROR_EOF) return SSM_OK;
    return ret < 0 ? code(ret) : SSM_OK;
}

static void crop(AVFrame *f) {
    if (f->format == AV_PIX_FMT_CUDA) {
        /* Only right and bottom, for hardware frames; left and top are applied by the
         * reader, as plane offsets. */
        if (av_frame_apply_cropping(f, 0) < 0) f->crop_left = f->crop_top = 0;
    } else if (av_frame_apply_cropping(f, AV_FRAME_CROP_UNALIGNED) < 0) {
        f->crop_left = f->crop_top = f->crop_right = f->crop_bottom = 0;
    }
}

int ssm_vdec_receive(ssm_vdec *d, ssm_frame **out) {
    AVFrame *f;
    if (d->nb_pending) {
        f = d->pending[0];
        d->nb_pending--;
        memmove(d->pending, d->pending + 1, d->nb_pending * sizeof *d->pending);
    } else {
        f = av_frame_alloc();
        if (!f) return AVERROR(ENOMEM);
        tls_vdec = d;
        int ret = avcodec_receive_frame(d->ctx, f);
        tls_vdec = NULL;
        if (ret < 0) {
            av_frame_free(&f);
            int reopened = reopen_if_stuck(d);
            if (reopened < 0) return reopened;
            if (reopened) return ssm_vdec_receive(d, out);
            return code(ret);
        }
    }
    if (d->replaying) {
        /* The first frame: if the GPU failed on the way to it, it's from the CPU, and
         * starting again (as reopen_if_stuck would have, had it known) comes first. */
        int reopened = reopen_if_stuck(d);
        if (reopened) {
            av_frame_free(&f);
            return reopened < 0 ? reopened : ssm_vdec_receive(d, out);
        }
        free_replay(d);
        d->replaying = 0;
    }
    if (f->format == AV_PIX_FMT_VIDEOTOOLBOX) {
        /* Read in place (the surface is shared memory), or else copied out. */
        AVFrame *sw = av_frame_alloc();
        int ret = sw ? av_hwframe_map(sw, f, AV_HWFRAME_MAP_READ) : AVERROR(ENOMEM);
        if (ret < 0 && sw) {
            av_frame_unref(sw);
            ret = av_hwframe_transfer_data(sw, f, 0);
        }
        if (ret >= 0) ret = av_frame_copy_props(sw, f);
        if (ret < 0) {
            av_frame_free(&sw);
            av_frame_free(&f);
            return ret;
        }
        sw->width = f->width;
        sw->height = f->height;
        av_frame_free(&f);
        f = sw;
        if (!d->hw_frames) {
            lock_take(&d->lock);
            d->hw_frames = 1;
            bump(d);
            lock_give(&d->lock);
        }
    }
    crop(f);
    ssm_frame *fr = av_mallocz(sizeof *fr);
    if (!fr) {
        av_frame_free(&f);
        return AVERROR(ENOMEM);
    }
    fr->f = f;
    fr->tb = d->tb;
    *out = fr;
    return SSM_OK;
}

void ssm_vdec_flush(ssm_vdec *d) {
    avcodec_flush_buffers(d->ctx);
    free_pending(d);
    free_replay(d);
    d->eof_sent = 0;
    d->replaying = could_reopen(d);
}

int ssm_vdec_serial(ssm_vdec *d) {
    lock_take(&d->lock);
    int s = d->serial;
    lock_give(&d->lock);
    return s;
}

void ssm_vdec_get_status(ssm_vdec *d, ssm_vdec_status *out) {
    lock_take(&d->lock);
    out->serial = d->serial;
    out->hw_state = d->hw_state;
    out->device_error = d->device_error;
    out->codec_id = d->par->codec_id;
    out->profile = d->profile;
    out->sw_pix_fmt = d->sw_pix_fmt;
    out->width = d->width;
    out->height = d->height;
    out->hw_only = d->ctx && d->sw_codec != d->ctx->codec;
    out->hw_frames = d->hw_frames;
    out->nb_messages = d->nb_messages;
    memcpy(out->messages, d->messages, sizeof out->messages);
    lock_give(&d->lock);
}

int ssm_vdec_convert(ssm_vdec *d, ssm_frame *fr, const char *format, int src_full, int dst_full, int dst_matrix) {
    enum AVPixelFormat dst = av_get_pix_fmt(format);
    AVFrame *src = fr->f;
    if (dst == AV_PIX_FMT_NONE || src->format == AV_PIX_FMT_CUDA) return AVERROR(EINVAL);
    int key[7] = {src->format, src->width, src->height, dst, src_full, dst_full, dst_matrix};
    if (!d->sws || memcmp(key, d->sws_key, sizeof key)) {
        sws_freeContext(d->sws);
        d->sws = sws_getContext(src->width, src->height, src->format, src->width, src->height, dst,
                                SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT | SWS_FULL_CHR_H_INP, NULL,
                                NULL, NULL);
        if (!d->sws) return AVERROR(EINVAL);
        /* For RGB in, `table` gives the YUV matrix out; between YUV formats, no matrix is
         * applied, only the range (kept the same by the caller). */
        const int *table = sws_getCoefficients(dst_matrix > 0 ? dst_matrix : SWS_CS_DEFAULT);
        sws_setColorspaceDetails(d->sws, table, src_full, table, dst_full, 0, 1 << 16, 1 << 16);
        memcpy(d->sws_key, key, sizeof key);
    }
    AVFrame *o = av_frame_alloc();
    if (!o) return AVERROR(ENOMEM);
    o->format = dst;
    o->width = src->width;
    o->height = src->height;
    int ret = av_frame_get_buffer(o, 0);
    if (ret >= 0) ret = av_frame_copy_props(o, src);
    if (ret >= 0)
        ret = sws_scale(d->sws, (const uint8_t *const *)src->data, src->linesize, 0, src->height, o->data,
                        o->linesize);
    if (ret < 0) {
        av_frame_free(&o);
        return ret;
    }
    o->color_range = dst_full ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    if (dst_matrix > 0) o->colorspace = dst_matrix;
    av_frame_free(&fr->f);
    fr->f = o;
    return 0;
}

void ssm_frame_get_info(const ssm_frame *fr, ssm_frame_info *out) {
    memset(out, 0, sizeof *out);
    const AVFrame *f = fr->f;
    out->format = f->format;
    out->cuda = f->format == AV_PIX_FMT_CUDA;
    out->sw_format = f->format;
    if (out->cuda && f->hw_frames_ctx) out->sw_format = ((AVHWFramesContext *)f->hw_frames_ctx->data)->sw_format;
    out->width = f->width;
    out->height = f->height;
    out->crop_left = (int)f->crop_left;
    out->crop_top = (int)f->crop_top;
    out->pts = f->best_effort_timestamp;
    out->duration = f->duration;
    out->tb_num = fr->tb.num;
    out->tb_den = fr->tb.den;
    out->key = !!(f->flags & AV_FRAME_FLAG_KEY);
    out->interlaced = !!(f->flags & AV_FRAME_FLAG_INTERLACED);
    out->top_field_first = !!(f->flags & AV_FRAME_FLAG_TOP_FIELD_FIRST);
    out->repeat_pict = f->repeat_pict;
    out->sar_num = f->sample_aspect_ratio.num;
    out->sar_den = f->sample_aspect_ratio.den;
    out->colour.matrix = f->colorspace;
    out->colour.primaries = f->color_primaries;
    out->colour.transfer = f->color_trc;
    out->colour.range = f->color_range;
    out->colour.chroma_location = f->chroma_location;
    const AVFrameSideData *sd = av_frame_get_side_data(f, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
    if (sd) mastering((const AVMasteringDisplayMetadata *)sd->data, &out->hdr);
    sd = av_frame_get_side_data(f, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
    if (sd) {
        const AVContentLightMetadata *cll = (const AVContentLightMetadata *)sd->data;
        out->hdr.has_light_level = 1;
        out->hdr.max_cll = cll->MaxCLL;
        out->hdr.max_fall = cll->MaxFALL;
    }
    out->hdr10plus = av_frame_get_side_data(f, AV_FRAME_DATA_DYNAMIC_HDR_PLUS) != NULL;
    out->dovi = av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_METADATA) != NULL ||
                av_frame_get_side_data(f, AV_FRAME_DATA_DOVI_RPU_BUFFER) != NULL;
    for (int i = 0; i < 4; i++) {
        out->data[i] = (uint64_t)(uintptr_t)f->data[i];
        out->linesize[i] = f->linesize[i];
    }
}

void ssm_frame_free(ssm_frame *fr) {
    if (!fr) return;
    av_frame_free(&fr->f);
    av_free(fr);
}

/* ---- Audio ---- */

static int open_plain(ssm_media *m, int stream, AVCodecContext **out, char *err, size_t err_len) {
    const AVStream *st = m->fmt->streams[stream];
    const AVCodec *codec = avcodec_find_decoder(st->codecpar->codec_id);
    if (!codec) {
        snprintf(err, err_len, "FFmpeg has no decoder for %s", avcodec_get_name(st->codecpar->codec_id));
        return AVERROR_DECODER_NOT_FOUND;
    }
    AVCodecContext *c = avcodec_alloc_context3(codec);
    if (!c) return AVERROR(ENOMEM);
    int ret = avcodec_parameters_to_context(c, st->codecpar);
    if (ret >= 0) {
        c->pkt_timebase = st->time_base;
        ret = avcodec_open2(c, codec, NULL);
    }
    if (ret < 0) {
        set_err(err, err_len, "couldn't open the decoder", ret);
        avcodec_free_context(&c);
        return ret;
    }
    *out = c;
    return 0;
}

int ssm_adec_open(ssm_media *m, int stream, int rate, int channels, ssm_adec **out, char *err, size_t err_len) {
    if (rate <= 0 || channels <= 0) {
        snprintf(err, err_len, "no output format (%d Hz, %d channels)", rate, channels);
        return AVERROR(EINVAL);
    }
    ssm_adec *d = av_mallocz(sizeof *d);
    if (!d) return AVERROR(ENOMEM);
    int ret = open_plain(m, stream, &d->ctx, err, err_len);
    d->frame = av_frame_alloc();
    if (ret < 0 || !d->frame) {
        ssm_adec_close(d);
        return ret < 0 ? ret : AVERROR(ENOMEM);
    }
    d->tb = m->fmt->streams[stream]->time_base;
    d->out_rate = rate;
    d->out_channels = channels;
    d->in_format = -1;
    *out = d;
    return 0;
}

void ssm_adec_close(ssm_adec *d) {
    if (!d) return;
    avcodec_free_context(&d->ctx);
    swr_free(&d->swr);
    av_channel_layout_uninit(&d->in_layout);
    av_frame_free(&d->frame);
    av_free(d->buf);
    av_free(d);
}

int ssm_adec_send(ssm_adec *d, const ssm_packet *p) {
    int ret = avcodec_send_packet(d->ctx, p ? p->pkt : NULL);
    if (!p && ret == AVERROR_EOF) return SSM_OK;
    return ret < 0 ? code(ret) : SSM_OK;
}

static int setup_resampler(ssm_adec *d, const AVFrame *f) {
    AVChannelLayout in = {0}, out = {0};
    int ret = av_channel_layout_copy(&in, &f->ch_layout);
    if (ret < 0) return ret;
    if (in.order == AV_CHANNEL_ORDER_UNSPEC) {
        int n = in.nb_channels;
        av_channel_layout_uninit(&in);
        av_channel_layout_default(&in, n);
    }
    /* The same number of channels: as they are, in FFmpeg's order (WAVE's). Otherwise mixed
     * to the usual layout for that many. */
    if (in.nb_channels == d->out_channels)
        ret = av_channel_layout_copy(&out, &in);
    else
        av_channel_layout_default(&out, d->out_channels);
    swr_free(&d->swr);
    if (ret >= 0)
        ret = swr_alloc_set_opts2(&d->swr, &out, AV_SAMPLE_FMT_FLT, d->out_rate, &in, f->format, f->sample_rate, 0,
                                  NULL);
    if (ret >= 0) {
        /* A downmix as ITU-R BS.775 has it: centre and surrounds at -3 dB, plus the LFE at
         * -6 dB rather than dropped; then scaled so the sum can't clip. */
        av_opt_set_double(d->swr, "center_mix_level", M_SQRT1_2, 0);
        av_opt_set_double(d->swr, "surround_mix_level", M_SQRT1_2, 0);
        av_opt_set_double(d->swr, "lfe_mix_level", 0.5, 0);
        av_opt_set_double(d->swr, "rematrix_maxval", 1.0, 0);
        ret = swr_init(d->swr);
    }
    av_channel_layout_uninit(&d->in_layout);
    av_channel_layout_copy(&d->in_layout, &f->ch_layout);
    d->in_rate = f->sample_rate;
    d->in_format = f->format;
    av_channel_layout_uninit(&in);
    av_channel_layout_uninit(&out);
    if (ret < 0) swr_free(&d->swr);
    return ret;
}

static int reserve(ssm_adec *d, int frames) {
    if (frames <= d->cap) return 0;
    float *buf = av_realloc_array(d->buf, (size_t)frames * d->out_channels, sizeof(float));
    if (!buf) return AVERROR(ENOMEM);
    d->buf = buf;
    d->cap = frames;
    return 0;
}

int ssm_adec_receive(ssm_adec *d, ssm_audio_chunk *out) {
    memset(out, 0, sizeof *out);
    for (;;) {
        if (d->drained) return SSM_EOF;
        int ret = avcodec_receive_frame(d->ctx, d->frame);
        if (ret == AVERROR(EAGAIN)) return SSM_AGAIN;
        if (ret == AVERROR_EOF) {
            /* The resampler's tail. */
            d->drained = 1;
            if (!d->swr) return SSM_EOF;
            int n = swr_get_out_samples(d->swr, 0);
            if (n <= 0 || reserve(d, n) < 0) return SSM_EOF;
            uint8_t *dst = (uint8_t *)d->buf;
            int got = swr_convert(d->swr, &dst, n, NULL, 0);
            if (got <= 0) return SSM_EOF;
            out->samples = d->buf;
            out->frames = got;
            out->has_pts = d->has_next;
            out->pts = d->next_pts;
            return SSM_OK;
        }
        if (ret < 0) return ret;
        AVFrame *f = d->frame;
        if (!d->swr || f->sample_rate != d->in_rate || f->format != d->in_format ||
            av_channel_layout_compare(&f->ch_layout, &d->in_layout)) {
            ret = setup_resampler(d, f);
            if (ret < 0) {
                av_frame_unref(f);
                return ret;
            }
        }
        int64_t delay = swr_get_delay(d->swr, d->out_rate);
        int has_pts = f->best_effort_timestamp != AV_NOPTS_VALUE;
        double pts = has_pts ? f->best_effort_timestamp * q(d->tb) - (double)delay / d->out_rate : d->next_pts;
        int n = swr_get_out_samples(d->swr, f->nb_samples);
        ret = n < 0 ? n : reserve(d, n);
        uint8_t *dst = (uint8_t *)d->buf;
        int got = ret < 0 ? ret : swr_convert(d->swr, &dst, n, (const uint8_t **)f->extended_data, f->nb_samples);
        av_frame_unref(f);
        if (got < 0) return got;
        if (got == 0) continue;
        out->samples = d->buf;
        out->frames = got;
        out->has_pts = has_pts || d->has_next;
        out->pts = pts;
        d->has_next = out->has_pts;
        d->next_pts = pts + (double)got / d->out_rate;
        return SSM_OK;
    }
}

void ssm_adec_flush(ssm_adec *d) {
    avcodec_flush_buffers(d->ctx);
    /* What the resampler holds is from before the seek. */
    swr_free(&d->swr);
    d->drained = 0;
    d->has_next = 0;
}

/* ---- Bitstreaming (IEC 61937) ---- */

struct ssm_spdif {
    AVFormatContext *oc;
    AVPacket *pkt;
    uint8_t *out; /* what the muxer wrote since the last ssm_spdif_write */
    int len, cap;
};

#if LIBAVFORMAT_VERSION_MAJOR >= 61
static int spdif_out(void *opaque, const uint8_t *buf, int size) {
#else
static int spdif_out(void *opaque, uint8_t *buf, int size) {
#endif
    ssm_spdif *s = opaque;
    if (s->len + size > s->cap) {
        int cap = FFMAX(s->cap * 2, s->len + size);
        uint8_t *grown = av_realloc(s->out, cap);
        if (!grown) return AVERROR(ENOMEM);
        s->out = grown;
        s->cap = cap;
    }
    memcpy(s->out + s->len, buf, size);
    s->len += size;
    return size;
}

int ssm_spdif_open(ssm_media *m, int stream, int dtshd_rate, ssm_spdif **out, char *err, size_t err_len) {
    const AVStream *in = m->fmt->streams[stream];
    ssm_spdif *s = av_mallocz(sizeof *s);
    if (!s) return AVERROR(ENOMEM);
    int ret = avformat_alloc_output_context2(&s->oc, NULL, "spdif", NULL);
    if (ret < 0 || !s->oc) {
        set_err(err, err_len, "this FFmpeg has no spdif muxer", ret);
        ssm_spdif_close(s);
        return ret < 0 ? ret : AVERROR_MUXER_NOT_FOUND;
    }
    AVStream *st = avformat_new_stream(s->oc, NULL);
    s->pkt = av_packet_alloc();
    unsigned char *buf = av_malloc(4096);
    if (!st || !s->pkt || !buf) {
        av_free(buf);
        ssm_spdif_close(s);
        return AVERROR(ENOMEM);
    }
    s->oc->pb = avio_alloc_context(buf, 4096, 1, s, NULL, spdif_out, NULL);
    if (!s->oc->pb) {
        av_free(buf);
        ssm_spdif_close(s);
        return AVERROR(ENOMEM);
    }
    s->oc->flags |= AVFMT_FLAG_CUSTOM_IO;
    ret = avcodec_parameters_copy(st->codecpar, in->codecpar);
    if (ret >= 0) {
        st->time_base = in->time_base;
        AVDictionary *opts = NULL;
        if (dtshd_rate > 0) av_dict_set_int(&opts, "dtshd_rate", dtshd_rate, 0);
        ret = avformat_write_header(s->oc, &opts);
        av_dict_free(&opts);
    }
    if (ret < 0) {
        set_err(err, err_len, "couldn't start wrapping it for bitstreaming", ret);
        ssm_spdif_close(s);
        return ret;
    }
    *out = s;
    return 0;
}

void ssm_spdif_close(ssm_spdif *s) {
    if (!s) return;
    if (s->oc) {
        if (s->oc->pb) {
            av_freep(&s->oc->pb->buffer);
            avio_context_free(&s->oc->pb);
        }
        avformat_free_context(s->oc);
    }
    av_packet_free(&s->pkt);
    av_free(s->out);
    av_free(s);
}

int ssm_spdif_write(ssm_spdif *s, const ssm_packet *p, const uint8_t **data, int *len) {
    s->len = 0;
    *data = NULL;
    *len = 0;
    int ret = av_packet_ref(s->pkt, p->pkt);
    if (ret < 0) return code(ret);
    s->pkt->stream_index = 0;
    /* The muxer takes no timestamps; the caller times the bursts. */
    s->pkt->pts = s->pkt->dts = AV_NOPTS_VALUE;
    ret = av_write_frame(s->oc, s->pkt);
    av_packet_unref(s->pkt);
    if (ret < 0) return code(ret);
    avio_flush(s->oc->pb);
    *data = s->out;
    *len = s->len;
    return SSM_OK;
}

/* ---- Subtitles ---- */

int ssm_sdec_open(ssm_media *m, int stream, ssm_sdec **out, char *err, size_t err_len) {
    ssm_sdec *d = av_mallocz(sizeof *d);
    if (!d) return AVERROR(ENOMEM);
    int ret = open_plain(m, stream, &d->ctx, err, err_len);
    if (ret < 0) {
        av_free(d);
        return ret;
    }
    *out = d;
    return 0;
}

void ssm_sdec_close(ssm_sdec *d) {
    if (!d) return;
    if (d->has_sub) avsubtitle_free(&d->sub);
    avcodec_free_context(&d->ctx);
    av_free(d);
}

const char *ssm_sdec_header(ssm_sdec *d, int *len) {
    *len = d->ctx->subtitle_header_size;
    return (const char *)d->ctx->subtitle_header;
}

int ssm_sdec_decode(ssm_sdec *d, const ssm_packet *p, ssm_sub_info *out) {
    memset(out, 0, sizeof *out);
    if (d->has_sub) {
        avsubtitle_free(&d->sub);
        d->has_sub = 0;
    }
    int got = 0;
    int ret = avcodec_decode_subtitle2(d->ctx, &d->sub, &got, p->pkt);
    if (ret < 0) return ret;
    if (!got) return 0;
    d->has_sub = 1;
    out->pts = d->sub.pts;
    out->start_ms = d->sub.start_display_time;
    out->end_ms = d->sub.end_display_time;
    out->nb_rects = (int)d->sub.num_rects;
    out->width = d->ctx->width;
    out->height = d->ctx->height;
    return 1;
}

void ssm_sdec_rect(ssm_sdec *d, int index, ssm_sub_rect *out) {
    memset(out, 0, sizeof *out);
    const AVSubtitleRect *r = d->sub.rects[index];
    out->bitmap = r->type == SUBTITLE_BITMAP;
    out->x = r->x;
    out->y = r->y;
    out->w = r->w;
    out->h = r->h;
    out->nb_colors = r->nb_colors;
    out->data = r->data[0];
    out->linesize = r->linesize[0];
    out->palette = (const uint32_t *)r->data[1];
    out->ass = r->ass;
    out->text = r->text;
}

void ssm_sdec_flush(ssm_sdec *d) { avcodec_flush_buffers(d->ctx); }

/* ---- Encoding (for export) ---- */

struct ssm_venc {
    AVCodecContext *ctx;
    AVFrame *frame; /* the converted picture handed to the encoder */
    struct SwsContext *sws;
    int sws_format, hdr;
};

static void nop_free(void *opaque, uint8_t *data) {
    (void)opaque;
    (void)data;
}

int ssm_has_encoder(const char *name) { return avcodec_find_encoder_by_name(name) != NULL; }

int ssm_venc_open(const ssm_venc_opts *o, ssm_venc **out, char *err, size_t err_len) {
    const AVCodec *codec = avcodec_find_encoder_by_name(o->codec);
    if (!codec) {
        snprintf(err, err_len, "this FFmpeg has no %s encoder", o->codec);
        return AVERROR_ENCODER_NOT_FOUND;
    }
    ssm_venc *e = av_mallocz(sizeof *e);
    if (!e) return AVERROR(ENOMEM);
    e->ctx = avcodec_alloc_context3(codec);
    e->frame = av_frame_alloc();
    if (!e->ctx || !e->frame) {
        ssm_venc_close(e);
        return AVERROR(ENOMEM);
    }
    AVCodecContext *c = e->ctx;
    e->hdr = o->hdr;
    c->width = o->width;
    c->height = o->height;
    c->time_base = (AVRational){o->tb_num, o->tb_den};
    c->framerate = (AVRational){o->rate_num, o->rate_den};
    c->pix_fmt = o->ten_bit ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    c->sample_aspect_ratio = (AVRational){1, 1};
    c->color_range = AVCOL_RANGE_MPEG;
    c->chroma_sample_location = AVCHROMA_LOC_LEFT;
    if (o->hdr) {
        c->color_primaries = AVCOL_PRI_BT2020;
        c->color_trc = AVCOL_TRC_SMPTE2084;
        c->colorspace = AVCOL_SPC_BT2020_NCL;
    } else {
        c->color_primaries = AVCOL_PRI_BT709;
        c->color_trc = AVCOL_TRC_BT709;
        c->colorspace = AVCOL_SPC_BT709;
    }
    c->gop_size = o->gop > 0 ? o->gop : 250;
    if (o->global_header) c->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
    AVDictionary *opts = NULL;
    if (o->preset && *o->preset) av_dict_set(&opts, "preset", o->preset, 0);
    av_dict_set(&opts, "tune", "hq", 0);
    av_dict_set(&opts, "rc", "vbr", 0);
    av_dict_set(&opts, "spatial-aq", "1", 0);
    if (o->cq > 0) {
        av_dict_set_int(&opts, "cq", o->cq, 0);
        c->bit_rate = 0;
    } else {
        c->bit_rate = o->bitrate;
        c->rc_max_rate = o->bitrate * 3 / 2;
        c->rc_buffer_size = (int)(o->bitrate * 2 > INT32_MAX ? INT32_MAX : o->bitrate * 2);
    }
    if (o->ten_bit && strstr(o->codec, "hevc")) av_dict_set(&opts, "profile", "main10", 0);
    if (o->ten_bit && strstr(o->codec, "h264")) av_dict_set(&opts, "profile", "high10", 0);
    int ret = avcodec_open2(c, codec, &opts);
    for (const AVDictionaryEntry *t = NULL; ret >= 0 && (t = av_dict_iterate(opts, t));)
        av_log(NULL, AV_LOG_WARNING, "%s doesn't take %s=%s\n", o->codec, t->key, t->value);
    av_dict_free(&opts);
    if (ret < 0) {
        set_err(err, err_len, "the encoder wouldn't start", ret);
        ssm_venc_close(e);
        return ret;
    }
    e->frame->format = c->pix_fmt;
    e->frame->width = c->width;
    e->frame->height = c->height;
    ret = av_frame_get_buffer(e->frame, 0);
    if (ret < 0) {
        set_err(err, err_len, "no memory for the encoder's pictures", ret);
        ssm_venc_close(e);
        return ret;
    }
    *out = e;
    return 0;
}

void ssm_venc_close(ssm_venc *e) {
    if (!e) return;
    avcodec_free_context(&e->ctx);
    av_frame_free(&e->frame);
    sws_freeContext(e->sws);
    av_free(e);
}

/* The picture's RGB as the encoder's YUV, on all the CPU's cores. */
static int venc_convert(ssm_venc *e, const uint8_t *data, int pitch, int format) {
    enum AVPixelFormat src = format == 0 ? AV_PIX_FMT_RGBA : format == 1 ? AV_PIX_FMT_X2BGR10LE : AV_PIX_FMT_RGBA64LE;
    AVCodecContext *c = e->ctx;
    if (!e->sws || e->sws_format != format) {
        sws_freeContext(e->sws);
        e->sws = sws_alloc_context();
        if (!e->sws) return AVERROR(ENOMEM);
        av_opt_set_int(e->sws, "srcw", c->width, 0);
        av_opt_set_int(e->sws, "srch", c->height, 0);
        av_opt_set_int(e->sws, "src_format", src, 0);
        av_opt_set_int(e->sws, "dstw", c->width, 0);
        av_opt_set_int(e->sws, "dsth", c->height, 0);
        av_opt_set_int(e->sws, "dst_format", c->pix_fmt, 0);
        av_opt_set_int(e->sws, "sws_flags", SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INP, 0);
        av_opt_set_int(e->sws, "threads", 0, 0);
        int ret = sws_init_context(e->sws, NULL, NULL);
        if (ret < 0) {
            sws_freeContext(e->sws);
            e->sws = NULL;
            return ret;
        }
        const int *table = sws_getCoefficients(e->hdr ? SWS_CS_BT2020 : SWS_CS_ITU709);
        sws_setColorspaceDetails(e->sws, table, 1, table, 0, 0, 1 << 16, 1 << 16);
        e->sws_format = format;
    }
    AVFrame *in = av_frame_alloc();
    if (!in) return AVERROR(ENOMEM);
    in->format = src;
    in->width = c->width;
    in->height = c->height;
    in->data[0] = (uint8_t *)data;
    in->linesize[0] = pitch;
    in->buf[0] = av_buffer_create((uint8_t *)data, (size_t)pitch * c->height, nop_free, NULL, AV_BUFFER_FLAG_READONLY);
    if (!in->buf[0]) {
        av_frame_free(&in);
        return AVERROR(ENOMEM);
    }
    int ret = av_frame_make_writable(e->frame);
    if (ret >= 0) ret = sws_scale_frame(e->sws, e->frame, in);
    av_frame_free(&in);
    return ret < 0 ? ret : 0;
}

int ssm_venc_send(ssm_venc *e, const uint8_t *data, int pitch, int format, int64_t pts) {
    if (!data) return code(avcodec_send_frame(e->ctx, NULL));
    int ret = venc_convert(e, data, pitch, format);
    if (ret < 0) return ret;
    e->frame->pts = pts;
    e->frame->color_range = e->ctx->color_range;
    e->frame->color_primaries = e->ctx->color_primaries;
    e->frame->color_trc = e->ctx->color_trc;
    e->frame->colorspace = e->ctx->colorspace;
    return code(avcodec_send_frame(e->ctx, e->frame));
}

int ssm_venc_send_yuv(ssm_venc *e, const uint8_t *y, int y_pitch, const uint8_t *uv, int uv_pitch, int64_t pts) {
    int ret = av_frame_make_writable(e->frame);
    if (ret < 0) return ret;
    int px = e->ctx->pix_fmt == AV_PIX_FMT_P010LE ? 2 : 1;
    av_image_copy_plane(e->frame->data[0], e->frame->linesize[0], y, y_pitch, e->ctx->width * px, e->ctx->height);
    av_image_copy_plane(e->frame->data[1], e->frame->linesize[1], uv, uv_pitch, e->ctx->width * px,
                        (e->ctx->height + 1) / 2);
    e->frame->pts = pts;
    e->frame->color_range = e->ctx->color_range;
    e->frame->color_primaries = e->ctx->color_primaries;
    e->frame->color_trc = e->ctx->color_trc;
    e->frame->colorspace = e->ctx->colorspace;
    return code(avcodec_send_frame(e->ctx, e->frame));
}

int ssm_venc_receive(ssm_venc *e, ssm_packet **out) {
    AVPacket *pkt = av_packet_alloc();
    if (!pkt) return AVERROR(ENOMEM);
    int ret = avcodec_receive_packet(e->ctx, pkt);
    if (ret < 0) {
        av_packet_free(&pkt);
        return code(ret);
    }
    ssm_packet *p = av_mallocz(sizeof *p);
    if (!p) {
        av_packet_free(&pkt);
        return AVERROR(ENOMEM);
    }
    p->pkt = pkt;
    p->tb = e->ctx->time_base;
    *out = p;
    return 0;
}

struct ssm_mux {
    AVFormatContext *oc;
    int started;
};

int ssm_mux_open(const char *path, const char *format, ssm_mux **out, char *err, size_t err_len) {
    ssm_mux *m = av_mallocz(sizeof *m);
    if (!m) return AVERROR(ENOMEM);
    int ret = avformat_alloc_output_context2(&m->oc, NULL, format && *format ? format : NULL, path);
    if (ret < 0 || !m->oc) {
        set_err(err, err_len, "no muxer for that", ret);
        ssm_mux_close(m);
        return ret < 0 ? ret : AVERROR_MUXER_NOT_FOUND;
    }
    ret = avio_open2(&m->oc->pb, path, AVIO_FLAG_WRITE, NULL, NULL);
    if (ret < 0) {
        set_err(err, err_len, "couldn't create the file", ret);
        ssm_mux_close(m);
        return ret;
    }
    *out = m;
    return 0;
}

int ssm_mux_global_header(ssm_mux *m) { return (m->oc->oformat->flags & AVFMT_GLOBALHEADER) != 0; }

static int mux_new_stream(ssm_mux *m, AVStream **st) {
    *st = avformat_new_stream(m->oc, NULL);
    return *st ? 0 : AVERROR(ENOMEM);
}

int ssm_mux_add_video(ssm_mux *m, ssm_venc *e, int turns) {
    AVStream *st;
    int ret = mux_new_stream(m, &st);
    if (ret < 0) return ret;
    ret = avcodec_parameters_from_context(st->codecpar, e->ctx);
    if (ret < 0) return ret;
    st->time_base = e->ctx->time_base;
    st->avg_frame_rate = e->ctx->framerate;
    if (turns & 3) {
        AVPacketSideData *sd = av_packet_side_data_new(&st->codecpar->coded_side_data, &st->codecpar->nb_coded_side_data,
                                                       AV_PKT_DATA_DISPLAYMATRIX, sizeof(int32_t) * 9, 0);
        /* The matrix turns anticlockwise for positive angles. */
        if (sd) av_display_rotation_set((int32_t *)sd->data, -90.0 * (turns & 3));
    }
    return st->index;
}

int ssm_mux_add_copy(ssm_mux *m, ssm_media *src, int stream, int *index) {
    const AVStream *in = src->fmt->streams[stream];
    const AVCodecParameters *par = in->codecpar;
    int attachment = par->codec_type == AVMEDIA_TYPE_ATTACHMENT;
    if (attachment ? strcmp(m->oc->oformat->name, "matroska") != 0
                   : avformat_query_codec(m->oc->oformat, par->codec_id, FF_COMPLIANCE_NORMAL) != 1)
        return SSM_AGAIN;
    /* MP4 players read only its own text subtitles (others it takes, but as data). */
    int mp4 = !strcmp(m->oc->oformat->name, "mp4") || !strcmp(m->oc->oformat->name, "mov");
    if (mp4 && par->codec_type == AVMEDIA_TYPE_SUBTITLE && par->codec_id != AV_CODEC_ID_MOV_TEXT) return SSM_AGAIN;
    AVStream *st;
    int ret = mux_new_stream(m, &st);
    if (ret < 0) return ret;
    ret = avcodec_parameters_copy(st->codecpar, par);
    if (ret < 0) return ret;
    st->codecpar->codec_tag = 0;
    st->time_base = in->time_base;
    st->disposition = in->disposition;
    av_dict_copy(&st->metadata, in->metadata, 0);
    *index = st->index;
    return SSM_OK;
}

void ssm_mux_copy_chapters(ssm_mux *m, ssm_media *src, double from, double to) {
    for (unsigned i = 0; i < src->fmt->nb_chapters; i++) {
        const AVChapter *c = src->fmt->chapters[i];
        double s = c->start * av_q2d(c->time_base), e = c->end * av_q2d(c->time_base);
        if (e <= from || s >= to) continue;
        s = s < from ? 0 : s - from;
        e = (e > to ? to : e) - from;
        AVChapter **list = av_realloc_array(m->oc->chapters, m->oc->nb_chapters + 1, sizeof *list);
        if (!list) return;
        m->oc->chapters = list;
        AVChapter *o = av_mallocz(sizeof *o);
        if (!o) return;
        o->id = c->id;
        o->time_base = (AVRational){1, 1000};
        o->start = (int64_t)(s * 1000);
        o->end = (int64_t)(e * 1000);
        av_dict_copy(&o->metadata, c->metadata, 0);
        m->oc->chapters[m->oc->nb_chapters++] = o;
    }
}

int ssm_mux_start(ssm_mux *m, char *err, size_t err_len) {
    AVDictionary *opts = NULL;
    if (!strcmp(m->oc->oformat->name, "mp4") || !strcmp(m->oc->oformat->name, "mov"))
        av_dict_set(&opts, "movflags", "+faststart", 0);
    int ret = avformat_write_header(m->oc, &opts);
    av_dict_free(&opts);
    if (ret < 0) {
        set_err(err, err_len, "couldn't start the file", ret);
        return ret;
    }
    m->started = 1;
    return 0;
}

int ssm_mux_write(ssm_mux *m, int index, const ssm_packet *p, int64_t offset) {
    AVPacket *pkt = av_packet_clone(p->pkt);
    if (!pkt) return AVERROR(ENOMEM);
    AVRational tb = p->tb;
    if (offset) {
        int64_t o = av_rescale_q(offset, AV_TIME_BASE_Q, tb);
        if (pkt->pts != AV_NOPTS_VALUE) pkt->pts -= o;
        if (pkt->dts != AV_NOPTS_VALUE) pkt->dts -= o;
    }
    pkt->stream_index = index;
    pkt->pos = -1;
    /* Subtitles that last "until the next" say so with all ones, which muxers refuse. */
    if (pkt->duration < 0 || pkt->duration >= 0xFFFFFFFFLL) pkt->duration = 0;
    av_packet_rescale_ts(pkt, tb, m->oc->streams[index]->time_base);
    int ret = av_interleaved_write_frame(m->oc, pkt);
    av_packet_free(&pkt);
    return ret < 0 ? ret : 0;
}

int ssm_mux_finish(ssm_mux *m) {
    if (!m->started) return 0;
    m->started = 0;
    int ret = av_write_trailer(m->oc);
    return ret < 0 ? ret : 0;
}

int64_t ssm_mux_bytes(ssm_mux *m) { return m->oc && m->oc->pb ? avio_tell(m->oc->pb) : 0; }

void ssm_mux_close(ssm_mux *m) {
    if (!m) return;
    if (m->oc) {
        if (m->oc->pb) avio_closep(&m->oc->pb);
        avformat_free_context(m->oc);
    }
    av_free(m);
}
