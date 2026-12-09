// Motion deblur: a trained network (weights in deblur_nn.h, from scripts/blur-train) that
// takes some of a long shutter's smear back off what moves. It sees the luma of the frame
// and the two before it, at half size (each 2x2 of samples as four channels), so a few
// dilated 3x3 layers reach far enough for long smears. Its output, back at full size, is
// added to the frame's luma; chroma's left as it is.
//
// Run as a pass a layer over 16x16 blocks of the half-size grid: `deblur_pack` makes the
// 12 input channels (padded to 16), each layer is on the tensor cores (mma.sync's 16x8x8
// half-float products, to float sums), with the channels between layers as half floats, a
// pixel's together, and `deblur_out` puts the change on the frame.
#include <cuda_fp16.h>
#include "deblur_nn.h"

struct Deblur {
    unsigned long long y0, y1, y2;  // luma: two frames before, one before, this frame
    int pitch0, pitch1, pitch2;
    int width, height;  // full size
    int w2, h2;  // half size
    int bytes, maxcode, shift, full;  // (1 << bits) - 1; bits under the samples; full range
    float strength;
    int pitch_out;
    unsigned long long in, a, b, d;  // the layers' channels (16, width, width halves; 8 floats)
    unsigned long long out;  // the luma written, in the source's format
};

__device__ __forceinline__ int sample(unsigned long long base, int pitch, int x, int y, int bytes) {
    const unsigned char* row = (const unsigned char*)base + (long long)y * pitch;
    return bytes == 1 ? row[x] : ((const unsigned short*)row)[x];
}

// Luma, 0 to 1 as limited range 8-bit video's code / 255 (as the network was trained on).
__device__ __forceinline__ float luma(const Deblur& s, unsigned long long p, int pitch, int x, int y) {
    float v = (float)(sample(p, pitch, x, y, s.bytes) >> s.shift) / s.maxcode;
    return s.full ? (16.f + v * 219.f) / 255.f : v;
}

// The input channels: frame f's 2x2 samples (dy * 2 + dx) as channel f * 4 + dy * 2 + dx,
// less a half (as PyTorch's pixel_unshuffle of y - 0.5).
extern "C" __global__ void deblur_pack(Deblur s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.w2 || y >= s.h2) return;
    __align__(16) __half c[16];
    unsigned long long p[3] = {s.y0, s.y1, s.y2};
    int pitch[3] = {s.pitch0, s.pitch1, s.pitch2};
#pragma unroll
    for (int f = 0; f < 3; f++)
#pragma unroll
        for (int k = 0; k < 4; k++) {
            int xx = min(2 * x + (k & 1), s.width - 1), yy = min(2 * y + (k >> 1), s.height - 1);
            c[f * 4 + k] = __float2half_rn(luma(s, p[f], pitch[f], xx, yy) - 0.5f);
        }
#pragma unroll
    for (int k = 12; k < 16; k++) c[k] = __float2half_rn(0.f);
    uint4* o = (uint4*)((__half*)s.in + ((long long)y * s.w2 + x) * 16);
    o[0] = ((uint4*)c)[0];
    o[1] = ((uint4*)c)[1];
}

__device__ __forceinline__ void mma(float* c, unsigned a0, unsigned a1, unsigned b) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b));
}

// Channels ch and ch + 1 of a pixel of a CI-channel buffer (zero outside the picture).
template <int CI>
__device__ __forceinline__ unsigned pair(const Deblur& s, unsigned long long buf, int x, int y, int ch) {
    if (x < 0 || y < 0 || x >= s.w2 || y >= s.h2) return 0u;
    return *((const unsigned*)((const __half*)buf + ((long long)y * s.w2 + x) * CI + ch));
}

// A 3x3 layer, dilated by D, CI -> CO channels: each tap a 16-pixel by CI-channel product
// with the tap's weights. A warp works a 16-pixel stretch of a row at a time; the weights
// are read as the generator laid them out, each thread's own fragments (cached, as all the
// warps read the same). Blocks are 128 threads, one a 16x16 block of the half-size grid.
// RELU: half floats out, with ReLU; otherwise floats, as they are (the last layer).
template <int CI, int CO, int D, bool RELU>
__device__ __forceinline__ void conv(const Deblur& s, const unsigned* W, const float* B, unsigned long long src,
                                     unsigned long long dst) {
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
                unsigned a0 = pair<CI>(s, src, x0 + g + dx, yy, ks * 8 + t * 2);
                unsigned a1 = pair<CI>(s, src, x0 + g + 8 + dx, yy, ks * 8 + t * 2);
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

#define WIDTH DEBLUR_WIDTH

extern "C" __global__ void deblur_first(Deblur s) { conv<16, WIDTH, 1, true>(s, DEBLUR_W0, DEBLUR_B0, s.in, s.a); }

// The middle layers, deblur_m0 on: from a to b, then b to a, and so on.
#define MID(i, dil, l)                                                                \
    extern "C" __global__ void deblur_m##i(Deblur s) {                                \
        conv<WIDTH, WIDTH, dil, true>(s, DEBLUR_W##l, DEBLUR_B##l, (i) & 1 ? s.b : s.a, \
                                      (i) & 1 ? s.a : s.b);                           \
    }
DEBLUR_MIDS(MID)

extern "C" __global__ void deblur_last(Deblur s) {
    conv<WIDTH, 8, 1, false>(s, DEBLUR_WLAST, DEBLUR_BLAST, DEBLUR_MID_COUNT & 1 ? s.b : s.a, s.d);
}

extern "C" __global__ void deblur_out(Deblur s) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= s.width || y >= s.height) return;
    int raw = sample(s.y2, s.pitch2, x, y, s.bytes);
    // PyTorch's pixel_shuffle: channel dy * 2 + dx of the half-size pixel; the network's
    // output is an eighth of that, in this video's range.
    float d = ((const float*)s.d)[((long long)(y >> 1) * s.w2 + (x >> 1)) * 8 + (y & 1) * 2 + (x & 1)];
    d *= 0.125f * s.strength * (s.full ? 255.f / 219.f : 1.f);
    float v = __saturatef((float)(raw >> s.shift) / s.maxcode + d);
    raw = __float2int_rn(v * s.maxcode) << s.shift;
    unsigned char* row = (unsigned char*)s.out + (long long)y * s.pitch_out;
    if (s.bytes == 1)
        row[x] = (unsigned char)raw;
    else
        ((unsigned short*)row)[x] = (unsigned short)raw;
}
