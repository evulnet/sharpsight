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
        float c[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) c[nt][0] = c[nt][2] = b[nt][0], c[nt][1] = c[nt][3] = b[nt][1];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            int dx = (k % 3 - 1) * D, yy = y + (k / 3 - 1) * D;
#pragma unroll
            for (int ks = 0; ks < KS; ks++) {
                unsigned a0 = pair<CI>(s, src, add, x0 + g + dx, yy, ks * 8 + t * 2);
                unsigned a1 = pair<CI>(s, src, add, x0 + g + 8 + dx, yy, ks * 8 + t * 2);
#pragma unroll
                for (int nt = 0; nt < NT; nt++) mma(c[nt], a0, a1, W[((k * KS + ks) * NT + nt) * 32 + lane]);
            }
        }
#pragma unroll
        for (int half = 0; half < 2; half++) {
            int x = x0 + g + half * 8;
            if (x >= s.w2) continue;
            long long at = ((long long)y * s.w2 + x) * CO;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                if (RELU)
                    *(__half2*)((__half*)dst + at + nt * 8 + t * 2) =
                        __floats2half2_rn(fmaxf(c[nt][half * 2], 0.f), fmaxf(c[nt][half * 2 + 1], 0.f));
                else
                    *(float2*)((float*)dst + at + nt * 8 + t * 2) = make_float2(c[nt][half * 2], c[nt][half * 2 + 1]);
            }
        }
    }
}
