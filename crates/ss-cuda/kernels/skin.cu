// Skin texture: a small trained network (weights in skin_nn.h, from
// scripts/texture-train) that puts a fine, even texture back on skin that a phone's noise
// reduction smoothed away. It sees only the luma; where it applies is decided by colour,
// softly (a skin-tone range of Cb, Cr and Y), so walls and clothes are left alone.
//
// Run as five passes over 16x16 blocks, one a layer, with the 16 channels between them kept
// as half floats in two buffers, a pixel's channels together. `skin_flags` first marks the
// blocks with any skin; the layers work only on those and the blocks next to them (the
// network sees 10 samples around, under a block's 16), and `skin_out` copies the rest.
// Values in the buffers outside those blocks are left from earlier frames: they reach no
// pixel that's skin (they'd have to cross 9 samples of worked-on blocks).
#include <cuda_fp16.h>
#include "skin_nn.h"

struct Skin {
    unsigned long long y, u, v;  // the source planes
    int pitch_y, pitch_c, width, height;
    int bytes, sx, sy, interleaved;
    int maxcode, shift, full;  // (1 << bits) - 1; bits under the samples (P010: 6); full range
    float strength;
    unsigned long long flags;  // a byte a block
    int fstride;  // blocks a row
    int pitch_out;
    unsigned long long a, b;  // the layers' channels: 16 halves a pixel, width x height
    unsigned long long out;  // the luma plane written, in the source's format
};

__device__ __forceinline__ int sample(unsigned long long base, int pitch, int x, int y, int bytes) {
    const unsigned char* row = (const unsigned char*)base + (long long)y * pitch;
    return bytes == 1 ? row[x] : ((const unsigned short*)row)[x];
}

// Luma, 0 to 1 as limited range 8-bit video's code / 255 (as the network was trained on).
__device__ __forceinline__ float luma(const Skin& s, int x, int y) {
    float v = (float)(sample(s.y, s.pitch_y, x, y, s.bytes) >> s.shift) / s.maxcode;
    return s.full ? (16.f + v * 219.f) / 255.f : v;
}

__device__ __forceinline__ float band(float v, float lo, float hi, float m) {
    float a = __saturatef((v - lo + m) / (2.f * m)), b = __saturatef((v - hi + m) / (2.f * m));
    return a * a * (3.f - 2.f * a) * (1.f - b * b * (3.f - 2.f * b));
}

// How much a pixel's colour is a skin tone, 0 to 1.
__device__ float gate(const Skin& s, int x, int y) {
    int cx = x >> s.sx, cy = y >> s.sy;
    int cb, cr;
    if (s.interleaved) {
        cb = sample(s.u, s.pitch_c, 2 * cx, cy, s.bytes);
        cr = sample(s.u, s.pitch_c, 2 * cx + 1, cy, s.bytes);
    } else {
        cb = sample(s.u, s.pitch_c, cx, cy, s.bytes);
        cr = sample(s.v, s.pitch_c, cx, cy, s.bytes);
    }
    float k = 256.f / (s.maxcode + 1);
    float u = (cb >> s.shift) * k, v = (cr >> s.shift) * k, l = luma(s, x, y) * 255.f;
    if (s.full) {
        u = 128.f + (u - 128.f) * (224.f / 255.f);
        v = 128.f + (v - 128.f) * (224.f / 255.f);
    }
    return band(u, 77.f, 127.f, 4.f) * band(v, 133.f, 173.f, 4.f) * band(l, 40.f, 1000.f, 4.f);
}

// The block's, or one beside it, has skin.
__device__ __forceinline__ bool near_skin(const Skin& s) {
    const unsigned char* f = (const unsigned char*)s.flags;
    int rows = (s.height + 15) / 16;
    for (int j = max((int)blockIdx.y - 1, 0); j <= min((int)blockIdx.y + 1, rows - 1); j++)
        for (int i = max((int)blockIdx.x - 1, 0); i <= min((int)blockIdx.x + 1, s.fstride - 1); i++)
            if (f[j * s.fstride + i]) return true;
    return false;
}

__device__ __forceinline__ void load16(const Skin& s, unsigned long long buf, int x, int y, float* c) {
    if (x < 0 || y < 0 || x >= s.width || y >= s.height) {
#pragma unroll
        for (int i = 0; i < 16; i++) c[i] = 0.f;
        return;
    }
    const uint4* p = (const uint4*)((const __half*)buf + ((long long)y * s.width + x) * 16);
    uint4 q[2] = {p[0], p[1]};
    const __half2* h = (const __half2*)q;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float2 f = __half22float2(h[i]);
        c[2 * i] = f.x;
        c[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void store16(const Skin& s, unsigned long long buf, int x, int y, const float* c) {
    uint4 q[2];
    __half2* h = (__half2*)q;
#pragma unroll
    for (int i = 0; i < 8; i++) h[i] = __floats2half2_rn(fmaxf(c[2 * i], 0.f), fmaxf(c[2 * i + 1], 0.f));
    uint4* p = (uint4*)((__half*)buf + ((long long)y * s.width + x) * 16);
    p[0] = q[0];
    p[1] = q[1];
}

extern "C" __global__ void skin_flags(Skin s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    bool skin = x < s.width && y < s.height && gate(s, x, y) > 0.f;
    skin = __syncthreads_or(skin);
    if (threadIdx.x == 0 && threadIdx.y == 0) ((unsigned char*)s.flags)[blockIdx.y * s.fstride + blockIdx.x] = skin;
}

extern "C" __global__ void skin_l0(Skin s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.width || y >= s.height || !near_skin(s)) return;
    float acc[16];
#pragma unroll
    for (int o = 0; o < 16; o++) acc[o] = SKIN_B0[o];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        int xx = x + (k % 3 - 1), yy = y + (k / 3 - 1);
        float in = xx < 0 || yy < 0 || xx >= s.width || yy >= s.height ? 0.f : luma(s, xx, yy) - 0.5f;
#pragma unroll
        for (int o = 0; o < 16; o++) acc[o] += SKIN_W0[o * 9 + k] * in;
    }
    store16(s, s.a, x, y, acc);
}

template <int D>
__device__ __forceinline__ void mid(const Skin& s, const float* W, const float* B, unsigned long long src,
                                    unsigned long long dst) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.width || y >= s.height || !near_skin(s)) return;
    float acc[16], in[16];
#pragma unroll
    for (int o = 0; o < 16; o++) acc[o] = B[o];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        load16(s, src, x + (k % 3 - 1) * D, y + (k / 3 - 1) * D, in);
#pragma unroll
        for (int o = 0; o < 16; o++)
#pragma unroll
            for (int i = 0; i < 16; i++) acc[o] += W[(o * 16 + i) * 9 + k] * in[i];
    }
    store16(s, dst, x, y, acc);
}

extern "C" __global__ void skin_l1(Skin s) { mid<2>(s, SKIN_W1, SKIN_B1, s.a, s.b); }
extern "C" __global__ void skin_l2(Skin s) { mid<4>(s, SKIN_W2, SKIN_B2, s.b, s.a); }
extern "C" __global__ void skin_l3(Skin s) { mid<2>(s, SKIN_W3, SKIN_B3, s.a, s.b); }

extern "C" __global__ void skin_out(Skin s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.width || y >= s.height) return;
    int raw = sample(s.y, s.pitch_y, x, y, s.bytes);
    unsigned char* row = (unsigned char*)s.out + (long long)y * s.pitch_out;
    float g = ((const unsigned char*)s.flags)[blockIdx.y * s.fstride + blockIdx.x] ? gate(s, x, y) : 0.f;
    if (g > 0.f) {
        float acc = SKIN_B4[0], in[16];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            load16(s, s.b, x + (k % 3 - 1), y + (k / 3 - 1), in);
#pragma unroll
            for (int i = 0; i < 16; i++) acc += SKIN_W4[i * 9 + k] * in[i];
        }
        // The network's change, in this video's range.
        float d = acc / 16.f * g * s.strength * (s.full ? 255.f / 219.f : 1.f);
        float v = __saturatef((float)(raw >> s.shift) / s.maxcode + d);
        raw = __float2int_rn(v * s.maxcode) << s.shift;
    }
    if (s.bytes == 1)
        row[x] = (unsigned char)raw;
    else
        ((unsigned short*)row)[x] = (unsigned short)raw;
}
