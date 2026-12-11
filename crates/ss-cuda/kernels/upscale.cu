// Sharpsight's own 2x upscaler: a trained network (weights from scripts/upscale-train)
// that sees the luma of the frame and the two before it and gives what a bicubic upscale
// misses: detail that stays put from frame to frame. Built twice:
// - as it is (upscale.ptx, weights in upscale_nn.h): working at half the video's size
//   (each 2x2 of samples, three frames, as 12 channels), so a few dilated 3x3 layers reach
//   far enough for what moves; each half-size sample gives 4x4 of the picture twice the
//   size.
// - with UPSCALE_FULL defined (upscale_full.ptx, weights in upscale_full_nn.h): at the
//   video's own size (the three frames' samples as 3 channels), each sample giving 2x2;
//   four times the work, for more detail.
//
// It takes the converted picture (packed RGB, 8 or 10 bits a colour, as VSR does) and
// makes one twice the size: each colour upscaled bicubically (as PyTorch's, which the
// network was trained with), plus the network's luma change on each, times that colour's
// slope against luma there (so colour edges get the detail too). Or, given VSR's upscale of the same picture (the same size and
// packing), a mix of the two: the two make different mistakes, so the mix is closer to
// the truth than either (see docs/research.md).
//
// Per frame: `upscale_luma` (this frame's luma, kept for the next two), `upscale_pack`,
// the layers (nnconv.cuh), then `upscale_out`.
#include <cuda_fp16.h>
#ifdef UPSCALE_FULL
#include "upscale_full_nn.h"
#else
#include "upscale_nn.h"
#endif
#include "nnconv.cuh"

// The grid's samples are each UNSHUFFLE x UNSHUFFLE of the video's, and give OUT_SIDE x
// OUT_SIDE of the picture twice the size: the last layer's OUT_CH channels (padded to 8).
#define UNSHUFFLE UPSCALE_UNSHUFFLE
#define OUT_SIDE (2 * UNSHUFFLE)
#define OUT_CH (OUT_SIDE * OUT_SIDE < 8 ? 8 : OUT_SIDE * OUT_SIDE)

struct Upscale {
    unsigned long long src;  // the picture, packed RGB
    int src_pitch, width, height, format;  // format: 0 RGBA, 1 10-bit
    unsigned long long y0, y1, y2;  // luma (half floats, `width` a row): two frames before, one before, this
    int w2, h2;  // the grid's size: the video's over UNSHUFFLE, rounded up
    float strength;
    unsigned long long in, f, a, b, d;  // the layers' channels (16, width, width, width halves; OUT_CH floats)
    unsigned long long out;  // twice the size, packed as `src`
    int out_pitch;
    unsigned long long vsr;  // VSR's upscale, as `out`, to mix with (or 0)
    int vsr_pitch;
    float mix;  // how much of ours in the mix (0 to 1)
};

__device__ inline float3 load(unsigned long long base, int pitch, int x, int y, int format) {
    const unsigned char* row = (const unsigned char*)base + (long long)y * pitch;
    if (format == 0) {
        uchar4 c = ((const uchar4*)row)[x];
        return make_float3(c.x / 255.0f, c.y / 255.0f, c.z / 255.0f);
    }
    unsigned v = ((const unsigned*)row)[x];
    return make_float3((v & 1023u) / 1023.0f, ((v >> 10) & 1023u) / 1023.0f, ((v >> 20) & 1023u) / 1023.0f);
}

__device__ inline void store(unsigned long long base, int pitch, int x, int y, int format, float3 c) {
    c.x = __saturatef(c.x);
    c.y = __saturatef(c.y);
    c.z = __saturatef(c.z);
    unsigned char* row = (unsigned char*)base + (long long)y * pitch;
    if (format == 0) {
        ((uchar4*)row)[x] = make_uchar4((unsigned char)(c.x * 255.0f + 0.5f), (unsigned char)(c.y * 255.0f + 0.5f),
                                        (unsigned char)(c.z * 255.0f + 0.5f), 255);
        return;
    }
    ((unsigned*)row)[x] = (3u << 30) | (unsigned)(c.x * 1023.0f + 0.5f) | ((unsigned)(c.y * 1023.0f + 0.5f) << 10) |
                          ((unsigned)(c.z * 1023.0f + 0.5f) << 20);
}

// This frame's luma as the network was trained on it: limited range 8-bit video's code /
// 255, from BT.709's weights of the (gamma-encoded) colours.
extern "C" __global__ void upscale_luma(Upscale s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.width || y >= s.height) return;
    float3 c = load(s.src, s.src_pitch, x, y, s.format);
    float v = (16.f + 219.f * (0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z)) / 255.f;
    ((__half*)s.y2)[(long long)y * s.width + x] = __float2half_rn(v);
}

// The input channels: frame f's samples in a grid sample (dy * UNSHUFFLE + dx) as channel
// f * UNSHUFFLE^2 + dy * UNSHUFFLE + dx, less a half (as PyTorch's pixel_unshuffle of
// y - 0.5); the rest zero.
extern "C" __global__ void upscale_pack(Upscale s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.w2 || y >= s.h2) return;
    __align__(16) __half c[16];
    unsigned long long p[3] = {s.y0, s.y1, s.y2};
    constexpr int N = UNSHUFFLE * UNSHUFFLE;
#pragma unroll
    for (int f = 0; f < 3; f++)
#pragma unroll
        for (int k = 0; k < N; k++) {
            int xx = min(UNSHUFFLE * x + k % UNSHUFFLE, s.width - 1);
            int yy = min(UNSHUFFLE * y + k / UNSHUFFLE, s.height - 1);
            c[f * N + k] = __float2half_rn(__half2float(((const __half*)p[f])[(long long)yy * s.width + xx]) - 0.5f);
        }
#pragma unroll
    for (int k = 3 * N; k < 16; k++) c[k] = __float2half_rn(0.f);
    uint4* o = (uint4*)((__half*)s.in + ((long long)y * s.w2 + x) * 16);
    o[0] = ((uint4*)c)[0];
    o[1] = ((uint4*)c)[1];
}

#define WIDTH UPSCALE_WIDTH

extern "C" __global__ void upscale_first(Upscale s) { conv<16, WIDTH, 1, true>(s, UPSCALE_W0, UPSCALE_B0, s.in, s.f); }

// The middle layers, upscale_m0 on: from f to a, then a to b, b to a, and so on.
#define MID(i, dil, l)                                                                               \
    extern "C" __global__ void upscale_m##i(Upscale s) {                                             \
        conv<WIDTH, WIDTH, dil, true>(s, UPSCALE_W##l, UPSCALE_B##l, (i) == 0 ? s.f : (i) & 1 ? s.a : s.b, \
                                      (i) & 1 ? s.b : s.a);                                          \
    }
UPSCALE_MIDS(MID)

// With a skip connection, the first layer's output's added to the last's input.
extern "C" __global__ void upscale_last(Upscale s) {
    conv<WIDTH, OUT_CH, 1, false>(s, UPSCALE_WLAST, UPSCALE_BLAST, UPSCALE_MID_COUNT & 1 ? s.a : s.b, s.d,
                              UPSCALE_SKIP ? s.f : 0ull);
}

// PyTorch's bicubic weights (a = -0.75): for samples up to one away, and one to two.
#define CUBIC_A (-0.75f)
__device__ inline float cubic_near(float x) { return ((CUBIC_A + 2.f) * x - (CUBIC_A + 3.f)) * x * x + 1.f; }
__device__ inline float cubic_far(float x) {
    return ((CUBIC_A * x - 5.f * CUBIC_A) * x + 8.f * CUBIC_A) * x - 4.f * CUBIC_A;
}

// The weights of four samples for a point `t` (0 to 1) past the second.
__device__ inline void cubic(float t, float w[4]) {
    w[0] = cubic_far(t + 1.f);
    w[1] = cubic_near(t);
    w[2] = cubic_near(1.f - t);
    w[3] = cubic_far(2.f - t);
}

// One thread a sample of the picture twice the size: the colours upscaled bicubically (as
// PyTorch's, align_corners off, edges repeated), plus the network's luma change (an eighth
// of its output, in limited range's steps, so a little more in full range's).
extern "C" __global__ void upscale_out(Upscale s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= 2 * s.width || y >= 2 * s.height) return;
    float sx = (x + 0.5f) * 0.5f - 0.5f, sy = (y + 0.5f) * 0.5f - 0.5f;
    int ix = (int)floorf(sx), iy = (int)floorf(sy);
    float wx[4], wy[4];
    cubic(sx - ix, wx);
    cubic(sy - iy, wy);
    float3 c = make_float3(0.f, 0.f, 0.f);
    // For the colours' slopes against luma over the same 4x4 samples, weighted by nearness
    // (a tent two samples wide, as convert.cu's chroma from luma): sums of weight, luma,
    // luma squared, each colour, luma times it and it squared.
    float sw = 0.f, sl = 0.f, sll = 0.f;
    float3 sc = make_float3(0.f, 0.f, 0.f), slc = sc, scc = sc;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int yy = min(max(iy - 1 + j, 0), s.height - 1);
        float ty = fmaxf(2.0f - fabsf((float)(j - 1) - (sy - iy)), 0.0f);
        float3 r = make_float3(0.f, 0.f, 0.f);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            float3 p = load(s.src, s.src_pitch, min(max(ix - 1 + i, 0), s.width - 1), yy, s.format);
            r.x += wx[i] * p.x;
            r.y += wx[i] * p.y;
            r.z += wx[i] * p.z;
            float w = ty * fmaxf(2.0f - fabsf((float)(i - 1) - (sx - ix)), 0.0f);
            float l = 0.2126f * p.x + 0.7152f * p.y + 0.0722f * p.z;
            sw += w;
            sl += w * l;
            sll += w * l * l;
            sc.x += w * p.x;
            sc.y += w * p.y;
            sc.z += w * p.z;
            slc.x += w * l * p.x;
            slc.y += w * l * p.y;
            slc.z += w * l * p.z;
            scc.x += w * p.x * p.x;
            scc.y += w * p.y * p.y;
            scc.z += w * p.z * p.z;
        }
        c.x += wy[j] * r.x;
        c.y += wy[j] * r.y;
        c.z += wy[j] * r.z;
    }
    // PyTorch's pixel_shuffle: channel dy * OUT_SIDE + dx of the grid's sample.
    float d = ((const float*)s.d)[((long long)(y / OUT_SIDE) * s.w2 + x / OUT_SIDE) * OUT_CH +
                                  (y % OUT_SIDE) * OUT_SIDE + x % OUT_SIDE];
    d *= 0.125f * s.strength * (255.f / 219.f);
    // The luma change goes on each colour times that colour's slope against luma around
    // here, trusted as far as luma explains the colour (1 everywhere is luma alone, the
    // colour as bicubic made it). So colour edges that are brightness edges, as most are,
    // get the network's detail too: on test frames, colour edges came 0.5 dB closer to the
    // original, and coloured text 2.4 dB (scripts/upscale-train/chroma_check.py). The
    // slopes' luma comes to 1 (least squares is linear; kept so after clamping), so luma's
    // as the network made it.
    float3 a = make_float3(1.f, 1.f, 1.f);
    float iw = 1.0f / sw, ml = sl * iw, vl = fmaxf(sll * iw - ml * ml, 0.0f);
    if (vl > (1.5f / 255.f) * (1.5f / 255.f)) {
        float3 mc = make_float3(sc.x * iw, sc.y * iw, sc.z * iw);
        float3 cov = make_float3(slc.x * iw - ml * mc.x, slc.y * iw - ml * mc.y, slc.z * iw - ml * mc.z);
        float vc = fmaxf(scc.x * iw - mc.x * mc.x, 0.f) + fmaxf(scc.y * iw - mc.y * mc.y, 0.f) +
                   fmaxf(scc.z * iw - mc.z * mc.z, 0.f);
        float t = __saturatef((cov.x * cov.x + cov.y * cov.y + cov.z * cov.z) / (vl * (vc + 1e-6f)));
        float il = 1.0f / vl;
        a.x = fminf(fmaxf(1.f + t * (cov.x * il - 1.f), -1.f), 4.f);
        a.y = fminf(fmaxf(1.f + t * (cov.y * il - 1.f), -1.f), 4.f);
        a.z = fminf(fmaxf(1.f + t * (cov.z * il - 1.f), -1.f), 4.f);
        float k = 1.f - (0.2126f * a.x + 0.7152f * a.y + 0.0722f * a.z);
        a = make_float3(a.x + k, a.y + k, a.z + k);
    }
    float3 o = make_float3(c.x + a.x * d, c.y + a.y * d, c.z + a.z * d);
    if (s.vsr) {
        float3 v = load(s.vsr, s.vsr_pitch, x, y, s.format);
        o = make_float3(v.x + s.mix * (o.x - v.x), v.y + s.mix * (o.y - v.y), v.z + s.mix * (o.z - v.z));
    }
    store(s.out, s.out_pitch, x, y, s.format, o);
}
