// Sharpsight's colour conversion: any planar or semi-planar YUV picture (8 to 16 bits,
// 4:2:0, 4:2:2 or 4:4:4) to RGBA, for Video Super Resolution (8 bits) or the display
// (16 bits). Compiled to PTX by scripts/build-kernels.ps1; the PTX is in the repo, so
// building Sharpsight doesn't need the CUDA toolkit.
//
// The host works out the matrix (BT.601, 709, 2020...), the range and the bit depth, and
// folds them into `Yuv.m` and `Yuv.off`, so this only has to read, upsample and multiply.
// Then, if the colours need managing (other primaries than the display's, or HDR), the
// colour stage: decode the transfer function to linear light, convert the gamut, tone map
// HDR down to the display's peak, and encode for the display.

#include <stdint.h>
#include <cuda_fp16.h>

// Transfer functions (`Yuv.in_tf`, `Yuv.out_tf`).
#define TF_GAMMA 1   // BT.1886: gamma 2.4 (SDR video, and what SDR displays are taken to do)
#define TF_PQ 2      // SMPTE ST 2084, absolute: 1.0 is 10000 nits
#define TF_HLG 3     // ARIB STD-B67, with the BT.2100 OOTF for the display's peak
#define TF_SRGB 4
#define TF_LINEAR 5  // linear, 1.0 is SDR white (scRGB is this, scaled by sdr_white / 80)

struct Yuv {
    unsigned long long y, u, v;  // planes; for interleaved chroma, `u` holds UV pairs
    int pitch_y, pitch_c;        // bytes
    int width, height;           // luma samples
    int bytes;                   // per sample: 1 or 2
    int sx, sy;                  // chroma subsampling, as shifts (4:2:0 is 1, 1)
    int interleaved;             // UV pairs (NV12, P010) rather than separate planes
    float scale;                 // sample * scale = code value, 0..1
    float hoff, voff;            // where chroma sits, in chroma samples, from its centre
    float m[9];                  // rgb = m * (yuv - off), row-major
    float off[3];
    // The colour stage, when `manage` is set. Linear light is relative to SDR white (1.0)
    // throughout; `sdr_white` (nits) ties that to PQ's absolute scale.
    int manage;
    int in_tf, out_tf;
    int tonemap;                 // BT.2390 EETF from src_peak down to dst_peak
    float g[9];                  // linear gamut conversion, row-major
    float sdr_white;             // nits
    float src_peak, dst_peak;    // nits
    float hlg_peak;              // nits the HLG OOTF is for
    float out_scale;             // multiplies the result (scRGB: sdr_white / 80)
    float pad_;
};

__device__ __forceinline__ float sample(unsigned long long plane, int pitch, int x, int y, int bytes, int step, int index) {
    const unsigned char* row = (const unsigned char*)plane + (long long)y * pitch;
    if (bytes == 1) return (float)__ldg(row + x * step + index);
    return (float)__ldg((const uint16_t*)row + x * step + index);
}

__device__ __forceinline__ float chroma(const Yuv& p, int x, int y, int which) {
    int cw = (p.width + (1 << p.sx) - 1) >> p.sx, ch = (p.height + (1 << p.sy) - 1) >> p.sy;
    x = min(max(x, 0), cw - 1);
    y = min(max(y, 0), ch - 1);
    if (p.interleaved) return sample(p.u, p.pitch_c, x, y, p.bytes, 2, which);
    return sample(which ? p.v : p.u, p.pitch_c, x, y, p.bytes, 1, 0);
}

// Catmull-Rom weights for a fractional position t.
__device__ __forceinline__ void cubic(float t, float w[4]) {
    float t2 = t * t, t3 = t2 * t;
    w[0] = -0.5f * t3 + t2 - 0.5f * t;
    w[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
    w[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
    w[3] = 0.5f * t3 - 0.5f * t2;
}

// Chroma at luma sample (x, y), upsampled with Catmull-Rom where it's subsampled.
__device__ void uv_at(const Yuv& p, int x, int y, float* u, float* v) {
    if (p.sx == 0 && p.sy == 0) {
        *u = chroma(p, x, y, 0);
        *v = chroma(p, x, y, 1);
        return;
    }
    float fx = p.sx ? (x + 0.5f) / (1 << p.sx) - 0.5f + p.hoff : (float)x;
    float fy = p.sy ? (y + 0.5f) / (1 << p.sy) - 0.5f + p.voff : (float)y;
    int ix = (int)floorf(fx), iy = (int)floorf(fy);
    float wx[4], wy[4];
    cubic(fx - ix, wx);
    cubic(fy - iy, wy);
    float su = 0.f, sv = 0.f;
    for (int j = 0; j < 4; j++) {
        float ru = 0.f, rv = 0.f;
        for (int i = 0; i < 4; i++) {
            ru += wx[i] * chroma(p, ix - 1 + i, iy - 1 + j, 0);
            rv += wx[i] * chroma(p, ix - 1 + i, iy - 1 + j, 1);
        }
        su += wy[j] * ru;
        sv += wy[j] * rv;
    }
    *u = su;
    *v = sv;
}

#define PQ_M1 0.1593017578125f
#define PQ_M2 78.84375f
#define PQ_C1 0.8359375f
#define PQ_C2 18.8515625f
#define PQ_C3 18.6875f

// PQ signal to nits / 10000.
__device__ __forceinline__ float pq_eotf(float e) {
    float p = powf(fmaxf(e, 0.0f), 1.0f / PQ_M2);
    return powf(fmaxf(p - PQ_C1, 0.0f) / (PQ_C2 - PQ_C3 * p), 1.0f / PQ_M1);
}

// Nits / 10000 to the PQ signal.
__device__ __forceinline__ float pq_oetf(float y) {
    float p = powf(fmaxf(y, 0.0f), PQ_M1);
    return powf((PQ_C1 + PQ_C2 * p) / (1.0f + PQ_C3 * p), PQ_M2);
}

// HLG signal to scene light, 0 to 1.
__device__ __forceinline__ float hlg_inverse_oetf(float e) {
    const float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
    e = fmaxf(e, 0.0f);
    return e <= 0.5f ? e * e / 3.0f : (expf((e - c) / a) + b) / 12.0f;
}

__device__ __forceinline__ float srgb_eotf(float v) {
    return v <= 0.04045f ? v / 12.92f : powf((fmaxf(v, 0.0f) + 0.055f) / 1.055f, 2.4f);
}

__device__ __forceinline__ float srgb_oetf(float v) {
    return v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

// To linear light, 1.0 being SDR white.
__device__ void to_linear(const Yuv& p, float rgb[3]) {
    switch (p.in_tf) {
    case TF_GAMMA:
        for (int i = 0; i < 3; i++) rgb[i] = powf(fmaxf(rgb[i], 0.0f), 2.4f);
        break;
    case TF_SRGB:
        for (int i = 0; i < 3; i++) rgb[i] = srgb_eotf(rgb[i]);
        break;
    case TF_PQ:
        for (int i = 0; i < 3; i++) rgb[i] = pq_eotf(rgb[i]) * (10000.0f / p.sdr_white);
        break;
    case TF_HLG: {
        // BT.2100's OOTF: display light = peak * Ys^(gamma - 1) * scene light, with the
        // system gamma for the peak it's shown at (1.2 at 1000 nits).
        float s[3];
        for (int i = 0; i < 3; i++) s[i] = hlg_inverse_oetf(rgb[i]);
        float ys = 0.2627f * s[0] + 0.6780f * s[1] + 0.0593f * s[2];
        float gamma = 1.2f + 0.42f * log10f(p.hlg_peak / 1000.0f);
        float k = p.hlg_peak / p.sdr_white * powf(fmaxf(ys, 1e-6f), gamma - 1.0f);
        for (int i = 0; i < 3; i++) rgb[i] = s[i] * k;
        break;
    }
    default:
        break;
    }
}

// BT.2390's EETF: compresses PQ signal `e` (of a source with peak `src`, as a PQ signal)
// into a display with peak `dst`, leaving the dark and middle alone.
__device__ __forceinline__ float eetf(float e, float src, float dst) {
    float x = e / src;              // normalised to the source's range
    float maxl = dst / src;
    float ks = 1.5f * maxl - 0.5f;  // where the knee starts
    if (x <= ks) return e;
    float t = (x - ks) / (1.0f - ks), t2 = t * t, t3 = t2 * t;
    float y = (2.0f * t3 - 3.0f * t2 + 1.0f) * ks + (t3 - 2.0f * t2 + t) * (1.0f - ks)
            + (-2.0f * t3 + 3.0f * t2) * maxl;
    return fminf(y, maxl) * src;
}

// Tone maps linear light (relative to SDR white) above the display's peak, on the largest
// component so hues hold, and in PQ so it follows what eyes see.
__device__ void tone_map(const Yuv& p, float rgb[3]) {
    float m = fmaxf(rgb[0], fmaxf(rgb[1], rgb[2]));
    if (m <= 0.0f) return;
    float nits = m * p.sdr_white;
    float src = pq_oetf(p.src_peak / 10000.0f), dst = pq_oetf(p.dst_peak / 10000.0f);
    float e = pq_oetf(nits / 10000.0f);
    float mapped = pq_eotf(eetf(e, src, dst)) * 10000.0f;
    float k = mapped / nits;
    for (int i = 0; i < 3; i++) rgb[i] *= k;
}

__device__ void from_linear(const Yuv& p, float rgb[3]) {
    switch (p.out_tf) {
    case TF_GAMMA:
        for (int i = 0; i < 3; i++) rgb[i] = powf(fminf(fmaxf(rgb[i], 0.0f), 1.0f), 1.0f / 2.4f);
        break;
    case TF_SRGB:
        for (int i = 0; i < 3; i++) rgb[i] = srgb_oetf(fminf(fmaxf(rgb[i], 0.0f), 1.0f));
        break;
    case TF_PQ:
        for (int i = 0; i < 3; i++) rgb[i] = pq_oetf(rgb[i] * (p.sdr_white / 10000.0f));
        break;
    default:
        break;
    }
}

__device__ void manage(const Yuv& p, float rgb[3]) {
    to_linear(p, rgb);
    float c[3] = {rgb[0], rgb[1], rgb[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.g[i * 3] * c[0] + p.g[i * 3 + 1] * c[1] + p.g[i * 3 + 2] * c[2];
    if (p.tonemap) tone_map(p, rgb);
    from_linear(p, rgb);
    for (int i = 0; i < 3; i++) rgb[i] *= p.out_scale;
}

__device__ __forceinline__ void rgb_at(const Yuv& p, int x, int y, float rgb[3]) {
    float yv = sample(p.y, p.pitch_y, x, y, p.bytes, 1, 0) * p.scale;
    float u, v;
    uv_at(p, x, y, &u, &v);
    float c[3] = {yv - p.off[0], u * p.scale - p.off[1], v * p.scale - p.off[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.m[i * 3] * c[0] + p.m[i * 3 + 1] * c[1] + p.m[i * 3 + 2] * c[2];
    if (p.manage) manage(p, rgb);
}

// A hash to dither with: different every pixel and every frame.
__device__ __forceinline__ float noise(unsigned x, unsigned y, unsigned frame, unsigned channel) {
    unsigned h = x * 0x8da6b343u ^ y * 0xd8163841u ^ frame * 0xcb1ab31fu ^ channel * 0x165667b1u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return (h & 0xffffff) * (1.0f / 16777216.0f);
}

// To 8-bit RGBA (alpha 255), with triangular dither of `dither` steps (1 for sources of more
// than 8 bits, 0 otherwise).
extern "C" __global__ void yuv_to_rgba8(Yuv p, unsigned long long out, int out_pitch, float dither, unsigned frame) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    uchar4 o;
    unsigned char* c = (unsigned char*)&o;
    for (int i = 0; i < 3; i++) {
        float d = dither * (noise(x, y, frame, i) + noise(x, y, frame, i + 3) - 1.0f);
        c[i] = (unsigned char)fminf(fmaxf(rgb[i] * 255.0f + d + 0.5f, 0.0f), 255.0f);
    }
    o.w = 255;
    *(uchar4*)((unsigned char*)out + (long long)y * out_pitch + x * 4) = o;
}

// To packed 10-bit RGB (R in the low bits, then G, B, and 2 bits of alpha, opaque), for VSR's
// 10-bit mode and the display, with triangular dither of `dither` 10-bit steps.
extern "C" __global__ void yuv_to_rgb10a2(Yuv p, unsigned long long out, int out_pitch, float dither, unsigned frame) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    unsigned o = 3u << 30;
    for (int i = 0; i < 3; i++) {
        float d = dither * (noise(x, y, frame, i) + noise(x, y, frame, i + 3) - 1.0f);
        o |= (unsigned)fminf(fmaxf(rgb[i] * 1023.0f + d + 0.5f, 0.0f), 1023.0f) << (10 * i);
    }
    *(unsigned*)((unsigned char*)out + (long long)y * out_pitch + x * 4) = o;
}

// To half-float RGBA (alpha 1), for the display: deep sources shown without VSR, and HDR.
// Values aren't clamped, so scRGB's out-of-gamut and over-white ones survive.
extern "C" __global__ void yuv_to_rgbaf16(Yuv p, unsigned long long out, int out_pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    __half2* o = (__half2*)((unsigned char*)out + (long long)y * out_pitch + x * 8);
    o[0] = __floats2half2_rn(rgb[0], rgb[1]);
    o[1] = __floats2half2_rn(rgb[2], 1.0f);
}

// How bright a PQ picture is, for tone mapping by scene: the largest and the sum of the
// means of max(R, G, B) (PQ signal) over 8x8 blocks, each sampled at 16 points. Blocks rather
// than pixels, so single hot pixels don't count. `out` is two 32-bit words, zeroed first:
// the largest mean (a float, compared as bits: they're positive) and the sum (a float).
// The host turns the colour stage off for this: it reads the signal as it is.
extern "C" __global__ void measure_pq(Yuv p, unsigned long long out) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    int x0 = bx * 8, y0 = by * 8;
    float mean = 0.0f;
    bool in = x0 < p.width && y0 < p.height;
    if (in) {
        float sum = 0.0f;
        for (int j = 0; j < 8; j += 2)
            for (int i = 0; i < 8; i += 2) {
                float rgb[3];
                rgb_at(p, min(x0 + i, p.width - 1), min(y0 + j, p.height - 1), rgb);
                sum += fmaxf(fmaxf(rgb[0], rgb[1]), rgb[2]);
            }
        mean = fminf(fmaxf(sum / 16.0f, 0.0f), 1.0f);
    }
    // Reduce across the warp first: one atomic a warp, not one a thread.
    float mx = mean, total = mean;
    for (int o = 16; o > 0; o >>= 1) {
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, o));
        total += __shfl_down_sync(0xffffffffu, total, o);
    }
    int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    if (lane == 0) {
        unsigned* o = (unsigned*)out;
        atomicMax(o, __float_as_uint(mx));
        atomicAdd((float*)(o + 1), total);
    }
}

// A small RGBA8 picture of the whole frame (for seek-bar thumbnails): each output pixel
// averages the source pixels it covers.
extern "C" __global__ void yuv_to_rgba8_thumb(Yuv p, unsigned long long out, int out_pitch, int ow, int oh) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= ow || y >= oh) return;
    int x0 = x * p.width / ow, x1 = max((x + 1) * p.width / ow, x0 + 1);
    int y0 = y * p.height / oh, y1 = max((y + 1) * p.height / oh, y0 + 1);
    // At most 4x4 taps: enough to avoid aliasing at thumbnail sizes, and cheap.
    int stepx = max((x1 - x0) / 4, 1), stepy = max((y1 - y0) / 4, 1);
    float sum[3] = {0, 0, 0};
    int n = 0;
    for (int sy = y0; sy < y1; sy += stepy)
        for (int sx = x0; sx < x1; sx += stepx) {
            float rgb[3];
            rgb_at(p, sx, sy, rgb);
            for (int i = 0; i < 3; i++) sum[i] += rgb[i];
            n++;
        }
    uchar4 o;
    o.x = (unsigned char)fminf(fmaxf(sum[0] / n * 255.0f + 0.5f, 0.0f), 255.0f);
    o.y = (unsigned char)fminf(fmaxf(sum[1] / n * 255.0f + 0.5f, 0.0f), 255.0f);
    o.z = (unsigned char)fminf(fmaxf(sum[2] / n * 255.0f + 0.5f, 0.0f), 255.0f);
    o.w = 255;
    *(uchar4*)((unsigned char*)out + (long long)y * out_pitch + x * 4) = o;
}
