// Recovering detail VSR smoothed away. VSR's picture, averaged back down to the video's
// size, is taken from the video itself: what's left (the residual) is what VSR removed, at
// the video's size: texture, grain, fine detail (and noise). Some of it, upscaled, is added
// to VSR's picture. Where VSR kept the detail the residual is about nothing, so its edges
// aren't sharpened twice.
//
// Pictures are packed RGB, 8 bits a colour (RGBA) or 10 (R in the low bits, then G, B, and
// 2 bits of alpha): `format` 0 or 1. The residual is half-float RGBA at the video's size.

#include <cuda_fp16.h>

__device__ inline float3 load(const unsigned char* row, int x, int format) {
    if (format == 0) {
        uchar4 c = ((const uchar4*)row)[x];
        return make_float3(c.x / 255.0f, c.y / 255.0f, c.z / 255.0f);
    }
    unsigned v = ((const unsigned*)row)[x];
    return make_float3((v & 1023u) / 1023.0f, ((v >> 10) & 1023u) / 1023.0f, ((v >> 20) & 1023u) / 1023.0f);
}

__device__ inline void store(unsigned char* row, int x, int format, float3 c) {
    c.x = fminf(fmaxf(c.x, 0.0f), 1.0f);
    c.y = fminf(fmaxf(c.y, 0.0f), 1.0f);
    c.z = fminf(fmaxf(c.z, 0.0f), 1.0f);
    if (format == 0) {
        uchar4* p = (uchar4*)row + x;
        uchar4 o = *p;
        o.x = (unsigned char)(c.x * 255.0f + 0.5f);
        o.y = (unsigned char)(c.y * 255.0f + 0.5f);
        o.z = (unsigned char)(c.z * 255.0f + 0.5f);
        *p = o;
        return;
    }
    unsigned* p = (unsigned*)row + x;
    unsigned a = *p & (3u << 30);
    *p = a | (unsigned)(c.x * 1023.0f + 0.5f) | ((unsigned)(c.y * 1023.0f + 0.5f) << 10) |
         ((unsigned)(c.z * 1023.0f + 0.5f) << 20);
}

// One thread a video pixel: the video's colour less the average of VSR's pixels it covers
// (weighted by how much of each it covers).
extern "C" __global__ void detail_residual(unsigned long long src, int src_pitch, int sw, int sh,
                                           unsigned long long big, int big_pitch, int bw, int bh,
                                           int format, unsigned long long res, int res_pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= sw || y >= sh) return;
    float sx = (float)bw / sw, sy = (float)bh / sh;
    float x0 = x * sx, x1 = (x + 1) * sx, y0 = y * sy, y1 = (y + 1) * sy;
    float3 sum = make_float3(0.0f, 0.0f, 0.0f);
    float total = 0.0f;
    for (int j = (int)floorf(y0); j < (int)ceilf(y1) && j < bh; j++) {
        float wy = fminf(y1, j + 1.0f) - fmaxf(y0, (float)j);
        const unsigned char* row = (const unsigned char*)big + (long long)j * big_pitch;
        for (int i = (int)floorf(x0); i < (int)ceilf(x1) && i < bw; i++) {
            float w = wy * (fminf(x1, i + 1.0f) - fmaxf(x0, (float)i));
            float3 c = load(row, i, format);
            sum.x += w * c.x;
            sum.y += w * c.y;
            sum.z += w * c.z;
            total += w;
        }
    }
    float3 s = load((const unsigned char*)src + (long long)y * src_pitch, x, format);
    float k = total > 0.0f ? 1.0f / total : 0.0f;
    __half2* o = (__half2*)((unsigned char*)res + (long long)y * res_pitch + x * 8);
    o[0] = __floats2half2_rn(s.x - sum.x * k, s.y - sum.y * k);
    o[1] = __floats2half2_rn(s.z - sum.z * k, 0.0f);
}

__device__ inline float3 residual_at(unsigned long long res, int res_pitch, int sw, int sh, int x, int y) {
    x = min(max(x, 0), sw - 1);
    y = min(max(y, 0), sh - 1);
    const __half2* p = (const __half2*)((const unsigned char*)res + (long long)y * res_pitch + x * 8);
    float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
    return make_float3(a.x, a.y, b.x);
}

// Catmull-Rom weights for a sample `t` (0 to 1) past the second of four.
__device__ inline void cubic(float t, float w[4]) {
    float t2 = t * t, t3 = t2 * t;
    w[0] = 0.5f * (-t3 + 2.0f * t2 - t);
    w[1] = 0.5f * (3.0f * t3 - 5.0f * t2 + 2.0f);
    w[2] = 0.5f * (-3.0f * t3 + 4.0f * t2 + t);
    w[3] = 0.5f * (t3 - t2);
}

// One thread a VSR pixel: the residual where it falls (bicubic), times `amount`, added.
extern "C" __global__ void detail_add(unsigned long long big, int big_pitch, int bw, int bh, int format,
                                      unsigned long long res, int res_pitch, int sw, int sh, float amount) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= bw || y >= bh) return;
    float u = (x + 0.5f) * sw / bw - 0.5f, v = (y + 0.5f) * sh / bh - 0.5f;
    int iu = (int)floorf(u), iv = (int)floorf(v);
    float wx[4], wy[4];
    cubic(u - iu, wx);
    cubic(v - iv, wy);
    float3 r = make_float3(0.0f, 0.0f, 0.0f);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            float w = wx[i] * wy[j];
            float3 c = residual_at(res, res_pitch, sw, sh, iu - 1 + i, iv - 1 + j);
            r.x += w * c.x;
            r.y += w * c.y;
            r.z += w * c.z;
        }
    }
    unsigned char* row = (unsigned char*)big + (long long)y * big_pitch;
    float3 c = load(row, x, format);
    store(row, x, format, make_float3(c.x + amount * r.x, c.y + amount * r.y, c.z + amount * r.z));
}
