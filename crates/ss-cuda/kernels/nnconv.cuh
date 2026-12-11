// The layers of the small trained networks that work at half size (deblur.cu, upscale.cu):
// 3x3 convolutions on the tensor cores (mma.sync's 16x8x8 half-float products, to float
// sums), with a pixel's channels together as half floats between layers. `S` is the
// kernel's settings: what's used here is its grid's size, `w2` by `h2`.
#pragma once
#include <cuda_fp16.h>

__device__ __forceinline__ void mma(float* c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// NN_K16: two input-channel steps a product, as m16n8k16, 5 to 15% faster again. It needs
// compute 8.0, so the networks are built again with it (*_k16.ptx), which the player picks
// on those GPUs (RTX 30 on). NN_F16ACC (on unless set to 0): half-float sums,
// twice the rate on GeForce cards. It made the denoiser 1.7 times as fast at 4K and the
// upscaler 1.55 times, for at most one 8-bit step on 1.5% of the denoised pixels and one
// 10-bit step of the upscaled ones (scripts/upscale-bench, docs/research.md).
#ifndef NN_F16ACC
#define NN_F16ACC 1
#endif
#if NN_F16ACC
typedef unsigned Acc;
constexpr int ACC_N = 2;
__device__ __forceinline__ void mma8(Acc* c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ void mma16(Acc* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                      unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void acc_init(Acc* c, float b0, float b1) {
    __half2 h = __floats2half2_rn(b0, b1);
    c[0] = c[1] = *(unsigned*)&h;
}
// Pixel `half` (0: g, 1: g + 8), channels t * 2 and + 1.
__device__ __forceinline__ float2 acc_get(const Acc* c, int half) { return __half22float2(*(const __half2*)&c[half]); }
#else
typedef float Acc;
constexpr int ACC_N = 4;
__device__ __forceinline__ void mma8(Acc* c, unsigned a0, unsigned a1, unsigned b) { mma(c, a0, a1, b); }
__device__ __forceinline__ void mma16(Acc* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                      unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void acc_init(Acc* c, float b0, float b1) { c[0] = c[2] = b0, c[1] = c[3] = b1; }
__device__ __forceinline__ float2 acc_get(const Acc* c, int half) { return make_float2(c[half * 2], c[half * 2 + 1]); }
#endif

// Channels ch and ch + 1 of a pixel of a CI-channel buffer (zero outside the picture); with
// `add`, another buffer's added (a skip connection).
template <int CI, class S>
__device__ __forceinline__ unsigned pair(const S& s, unsigned long long buf, unsigned long long add, int x, int y,
                                         int ch) {
    if (x < 0 || y < 0 || x >= s.w2 || y >= s.h2) return 0u;
    long long at = ((long long)y * s.w2 + x) * CI + ch;
    unsigned v = *((const unsigned*)((const __half*)buf + at));
    if (add) {
        __half2 r = __hadd2(*(const __half2*)&v, *((const __half2*)((const __half*)add + at)));
        v = *(unsigned*)&r;
    }
    return v;
}

// A 3x3 layer, dilated by D, CI -> CO channels: each tap a 16-pixel by CI-channel product
// with the tap's weights. A warp works a 16-pixel stretch of a row at a time; the weights
// are read as the generator laid them out, each thread's own fragments (cached, as all the
// warps read the same). Blocks are 128 threads, one a 16x16 block of the grid.
// RELU: half floats out, with ReLU; otherwise floats, as they are (the last layer). `add`
// (or 0): a buffer added to the input, as `src` laid out.
template <int CI, int CO, int D, bool RELU, class S>
__device__ __forceinline__ void conv(const S& s, const unsigned* W, const float* B, unsigned long long src,
                                     unsigned long long dst, unsigned long long add = 0) {
    constexpr int KS = CI / 8, NT = CO / 8;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, t = lane & 3;
    float b[NT][2];
#pragma unroll
    for (int nt = 0; nt < NT; nt++) b[nt][0] = B[nt * 8 + t * 2], b[nt][1] = B[nt * 8 + t * 2 + 1];
    int x0 = blockIdx.x * 16;
    for (int row = warp; row < 16; row += 4) {
        int y = blockIdx.y * 16 + row;
        if (y >= s.h2) break;
        // Pixels x0 + g (c[.][0..1]) and x0 + g + 8 (c[.][2..3]); output channels nt*8 + t*2, +1.
        Acc c[NT][ACC_N];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc_init(c[nt], b[nt][0], b[nt][1]);
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int dx = (k % 3 - 1) * D, yy = y + (k / 3 - 1) * D;
#if NN_K16
            static_assert(KS % 2 == 0, "m16n8k16 takes the input channels 16 at a time");
#pragma unroll
            for (int ks = 0; ks < KS; ks += 2) {
                unsigned a0 = pair<CI>(s, src, add, x0 + g + dx, yy, ks * 8 + t * 2);
                unsigned a1 = pair<CI>(s, src, add, x0 + g + 8 + dx, yy, ks * 8 + t * 2);
                unsigned a2 = pair<CI>(s, src, add, x0 + g + dx, yy, ks * 8 + 8 + t * 2);
                unsigned a3 = pair<CI>(s, src, add, x0 + g + 8 + dx, yy, ks * 8 + 8 + t * 2);
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
                    mma16(c[nt], a0, a1, a2, a3, W[((k * KS + ks) * NT + nt) * 32 + lane],
                          W[((k * KS + ks + 1) * NT + nt) * 32 + lane]);
            }
#else
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                unsigned a0 = pair<CI>(s, src, add, x0 + g + dx, yy, ks * 8 + t * 2);
                unsigned a1 = pair<CI>(s, src, add, x0 + g + 8 + dx, yy, ks * 8 + t * 2);
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma8(c[nt], a0, a1, W[((k * KS + ks) * NT + nt) * 32 + lane]);
            }
#endif
        }
#pragma unroll
        for (int half = 0; half < 2; half++) {
            int x = x0 + g + half * 8;
            if (x >= s.w2) continue;
            long long at = ((long long)y * s.w2 + x) * CO;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                float2 v = acc_get(c[nt], half);
                if (RELU)
                    *(__half2*)((__half*)dst + at + nt * 8 + t * 2) = __floats2half2_rn(fmaxf(v.x, 0.f), fmaxf(v.y, 0.f));
                else
                    *(float2*)((float*)dst + at + nt * 8 + t * 2) = v;
            }
        }
    }
}
