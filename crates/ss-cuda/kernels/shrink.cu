// Shrinking the picture first, as it comes from the decoder, when it's shown well below its
// size (a 4K video in a window): everything after (the networks, VSR, the conversion) then
// works on the pixels that are shown, not four times as many. Each plane on its own, in its
// own format (8 or 16-bit samples, UV pairs or not), with Catmull-Rom widened by how much it
// shrinks (as the display's shader), so detail finer than a pixel is averaged away rather
// than aliasing.
//
// Luma is averaged in linear light (and so are RGB video's planes): averaged as it's stored,
// a thin bright line or a star shrunk 3x kept a quarter of its brightness; in linear light,
// what a screen's light adds up to, it keeps it. Chroma's averaged as it is. And each sample
// is kept within the range of the ones it covers, so the kernel's lobes can't ring past
// them (in linear light, they would, as dark halos). On test frames against what a camera
// with that many pixels would see, that's 1.4 to 2.4 dB closer than averaging as stored
// (scripts/downscale-check).
#include <cuda_runtime.h>

struct Shrink {
    unsigned long long src, dst;
    int src_pitch, dst_pitch;
    int sw, sh, dw, dh;  // sizes, in samples (UV pairs count as one)
    int comps;  // 1, or 2 for UV pairs
    int bytes, shift, maxcode;  // sample size; bits under the samples; (1 << bits) - 1
    int light;  // 0: as stored; 1: linear, BT.1886's gamma 2.4; 2: linear, PQ
    float lo, range;  // codes of black and white's distance from it (luma), for `light`
};

__device__ __forceinline__ float cr(float x) {
    float a = fabsf(x);
    if (a < 1.f) return (1.5f * a - 2.5f) * a * a + 1.f;
    if (a < 2.f) return ((-0.5f * a + 2.5f) * a - 4.f) * a + 2.f;
    return 0.f;
}

__device__ __forceinline__ float read(const Shrink& s, int x, int y, int c) {
    const unsigned char* row = (const unsigned char*)s.src + (long long)y * s.src_pitch;
    int i = x * s.comps + c;
    if (s.bytes == 1) return (float)row[i];
    return (float)(((const unsigned short*)row)[i] >> s.shift);
}

__device__ __forceinline__ void write(const Shrink& s, int x, int y, int c, float v) {
    unsigned char* row = (unsigned char*)s.dst + (long long)y * s.dst_pitch;
    int code = min(max(__float2int_rn(v), 0), s.maxcode);
    int i = x * s.comps + c;
    if (s.bytes == 1)
        row[i] = (unsigned char)code;
    else
        ((unsigned short*)row)[i] = (unsigned short)(code << s.shift);
}

// PQ (SMPTE ST 2084): signal to linear and back, 0 to 1 each.
__device__ __forceinline__ float pq_to_linear(float e) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = powf(fmaxf(e, 0.f), 1.f / m2);
    return powf(fmaxf(p - c1, 0.f) / (c2 - c3 * p), 1.f / m1);
}

__device__ __forceinline__ float linear_to_pq(float y) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = powf(fmaxf(y, 0.f), m1);
    return powf((c1 + c2 * p) / (1.f + c3 * p), m2);
}

// A code to the light it stands for, and back. Below black (limited range's footroom) is
// kept as it is, scaled, so nothing's lost.
__device__ __forceinline__ float to_light(const Shrink& s, float code) {
    float e = (code - s.lo) / s.range;
    if (s.light == 0) return code;
    if (e <= 0.f) return e * 1e-3f;
    return s.light == 1 ? powf(e, 2.4f) : pq_to_linear(e);
}

__device__ __forceinline__ float from_light(const Shrink& s, float v) {
    if (s.light == 0) return v;
    float e = v <= 0.f ? v * 1e3f : (s.light == 1 ? powf(v, 1.f / 2.4f) : linear_to_pq(v));
    return s.lo + e * s.range;
}

// The most each way it shrinks with the full kernel (the engine shrinks 4x at most).
#define MOST 4.f

extern "C" __global__ void shrink_plane(Shrink s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.dw || y >= s.dh) return;
    float rx = fminf((float)s.sw / s.dw, MOST), ry = fminf((float)s.sh / s.dh, MOST);
    float px = (x + 0.5f) * ((float)s.sw / s.dw) - 0.5f, py = (y + 0.5f) * ((float)s.sh / s.dh) - 0.5f;
    int x0 = (int)ceilf(px - 2.f * rx), x1 = (int)floorf(px + 2.f * rx);
    int y0 = (int)ceilf(py - 2.f * ry), y1 = (int)floorf(py + 2.f * ry);
    // The samples it covers, for the range it's kept within: at least the nearest.
    float hx = fmaxf(0.5f * rx, 0.5f) + 1e-3f, hy = fmaxf(0.5f * ry, 0.5f) + 1e-3f;
    for (int c = 0; c < s.comps; c++) {
        float sum = 0.f, total = 0.f, lo = 1e30f, hi = -1e30f;
        for (int j = y0; j <= y1; j++) {
            float wy = cr((j - py) / ry);
            int yy = min(max(j, 0), s.sh - 1);
            bool iny = fabsf(j - py) <= hy;
            for (int i = x0; i <= x1; i++) {
                float w = cr((i - px) / rx) * wy;
                float v = to_light(s, read(s, min(max(i, 0), s.sw - 1), yy, c));
                sum += w * v;
                total += w;
                if (iny && fabsf(i - px) <= hx) {
                    lo = fminf(lo, v);
                    hi = fmaxf(hi, v);
                }
            }
        }
        float v = fminf(fmaxf(sum / total, lo), hi);
        write(s, x, y, c, from_light(s, v));
    }
}
