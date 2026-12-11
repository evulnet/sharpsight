// SDR video made HDR, by a formula (no network): in place of NVIDIA's RTX HDR, with the same
// settings, on any GPU and without NVIDIA's SDK. scripts/hdr-check/sdr_to_hdr.py is the same
// in NumPy, and measures it.
//
// SDR RGBA8 (BT.709, BT.1886's gamma 2.4) in; HDR10 out (PQ, BT.2020 primaries, RGB10A2 with
// R in the low bits), what RTX HDR gives, so the rest of the player's the same.
//
//   1. To linear light, 1 = SDR white.
//   2. Brightness (luma, Y) stretched: up to the knee, left as it is, so faces, skin and the
//      middle tones are as bright as SDR is on this display (the white set: Windows' SDR
//      brightness, scaled by "Middle grey", 50 = as set). Above it, a curve bending up to
//      the peak at SDR white, starting with the slope it had (no kink). "Contrast" sets its
//      bend: higher keeps more of the top range near SDR and lifts only the brightest
//      (lights, the sun, reflections); lower lifts all of it.
//   3. Colour kept: each channel scaled with Y (hue kept), and "Saturation" moves the
//      channels away from Y or towards it.
//   4. BT.709 to BT.2020, nits, PQ, 10 bits. With "Debanding", one 8-bit code of
//      triangular noise before (so stretched gradients don't step) and half a 10-bit code
//      after, changing each frame.
#include <cuda_runtime.h>

struct SdrToHdr {
    unsigned long long src, dst;
    int src_pitch, dst_pitch, w, h;
    float white;  // SDR white, nits
    float peak;  // nits
    float knee;  // linear, 0..1: where the stretch starts
    float bend;  // the curve's power, > 1
    float saturation;  // 1 neutral
    int deband;
    unsigned int frame;
};

__device__ __forceinline__ float rnd(unsigned int x, unsigned int y, unsigned int s) {
    unsigned int n = x * 0x27d4eb2du ^ y * 0x165667b1u ^ s * 0x9e3779b9u;
    n ^= n >> 15;
    n *= 0x85ebca6bu;
    n ^= n >> 13;
    n *= 0xc2b2ae35u;
    n ^= n >> 16;
    return (n & 0xffffff) / 16777216.f;
}

// Triangular noise, -1 to 1.
__device__ __forceinline__ float tpdf(unsigned int x, unsigned int y, unsigned int s) {
    return rnd(x, y, s) + rnd(x, y, s + 7919u) - 1.f;
}

__device__ __forceinline__ float linear_to_pq(float y) {
    const float m1 = 0.1593017578125f, m2 = 78.84375f, c1 = 0.8359375f, c2 = 18.8515625f, c3 = 18.6875f;
    float p = powf(fmaxf(y, 0.f), m1);
    return powf((c1 + c2 * p) / (1.f + c3 * p), m2);
}

// Y (linear, SDR white 1) to Y in units of SDR white, stretched.
__device__ __forceinline__ float stretch(const SdrToHdr& s, float y) {
    if (y <= s.knee) return y;
    float top = s.peak / s.white;
    float r = (top - s.knee) / (1.f - s.knee);
    float u = fminf((y - s.knee) / (1.f - s.knee), 1.f);
    return s.knee + (1.f - s.knee) * (u + (r - 1.f) * powf(u, s.bend));
}

extern "C" __global__ void sdr_to_hdr(SdrToHdr s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.w || y >= s.h) return;
    uchar4 p = ((const uchar4*)((const unsigned char*)s.src + (long long)y * s.src_pitch))[x];
    float e[3] = {p.x / 255.f, p.y / 255.f, p.z / 255.f};
    if (s.deband) {
        for (int c = 0; c < 3; c++) e[c] += tpdf(x, y, s.frame * 3u + c) / 255.f;
    }
    float l[3];
    for (int c = 0; c < 3; c++) l[c] = powf(fminf(fmaxf(e[c], 0.f), 1.f), 2.4f);
    float luma = 0.2126f * l[0] + 0.7152f * l[1] + 0.0722f * l[2];
    float out = stretch(s, luma);
    float k = luma > 1e-6f ? out / luma : 1.f;
    float o[3];
    for (int c = 0; c < 3; c++) {
        // Hue kept (scaled with Y), saturation about Y.
        float v = luma > 1e-6f ? out * (1.f + s.saturation * (l[c] / luma - 1.f)) : l[c] * k;
        o[c] = fmaxf(v, 0.f) * s.white;  // nits, BT.709
    }
    float r = 0.6274040f * o[0] + 0.3292820f * o[1] + 0.0433136f * o[2];
    float g = 0.0690970f * o[0] + 0.9195400f * o[1] + 0.0113612f * o[2];
    float b = 0.0163916f * o[0] + 0.0880132f * o[1] + 0.8955950f * o[2];
    float q[3] = {linear_to_pq(r / 10000.f), linear_to_pq(g / 10000.f), linear_to_pq(b / 10000.f)};
    unsigned int code[3];
    for (int c = 0; c < 3; c++) {
        float v = q[c] * 1023.f;
        if (s.deband) v += 0.5f * tpdf(x, y, s.frame * 3u + c + 101u);
        code[c] = (unsigned int)fminf(fmaxf(rintf(v), 0.f), 1023.f);
    }
    ((unsigned int*)((unsigned char*)s.dst + (long long)y * s.dst_pitch))[x] =
        code[0] | (code[1] << 10) | (code[2] << 20) | (3u << 30);
}
