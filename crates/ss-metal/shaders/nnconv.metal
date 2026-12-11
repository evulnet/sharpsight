// The small trained networks' 3x3 layers (ss-cuda's nnconv.cuh, for Metal): products of
// 8x8 SIMD group matrices, half floats in and float sums, with a pixel's channels together
// as half floats between layers.
//
// Channel buffers have a border of NN_PAD zero pixels all round (twice the most any
// layer's dilated by, for Winograd's 4x4 inputs below), so taps outside the picture read zeros with no checks: pixel (x, y) of a
// `w2`-wide grid is at ((y + NN_PAD) * pw + x + NN_PAD) * channels, pw = w2 + 2 * NN_PAD.
// Layers only write inside it, so the border stays zero.
//
// A SIMD group works NN_ROW pixels of a row (8 to a matrix's rows), all the output
// channels; a threadgroup's NN_GROUPS groups, those pixels of as many rows. Weights are [tap][ci][co] half floats;
// biases, 8 copies of the layer's `co` floats (a matrix's rows, to start the sums from).

constant int NN_PAD = 16;
// NN_ACC: the sums' type (float, or half as NVIDIA's build has by default).
#ifndef NN_ACC
#define NN_ACC float
#endif
// A SIMD group's pixels: NN_BLOCKS blocks of 8 along a row, each weight matrix loaded
// once for them all. (4 is much slower on an M4 Pro: too many registers.)
#ifndef NN_BLOCKS
#define NN_BLOCKS 2
#endif
// A threadgroup's SIMD groups, one a row.
#ifndef NN_GROUPS
#define NN_GROUPS 4
#endif
constant int NN_ROW = NN_BLOCKS * 8;

struct Conv {
    device const half* src;
    device const half* add;  // added to `src` (a skip connection), or null
    device uchar* dst;  // half floats with ReLU, otherwise floats
    device const half* w;
    device const float* bias;
    int w2, h2, pw, dilation;
};

// The matrix units' rate bounds this: on an M4 Pro a 48 -> 48 layer at 640x360 takes
// 3.15 ms, and 2.4 with no loads at all (about 4 TFLOPS); float or half sums, and the
// weights staged in threadgroup memory, made no difference.

// One tap's products for NN_BLOCKS blocks: all of `src`'s channels times the tap's weights.
template <int CI, int CO>
inline void nn_taps(thread simdgroup_matrix<NN_ACC, 8, 8> (&acc)[NN_BLOCKS][CO / 8], device const half* src,
                    device const half* wk) {
#pragma unroll
    for (int ks = 0; ks < CI / 8; ks++) {
        simdgroup_half8x8 a[NN_BLOCKS];
#pragma unroll
        for (int j = 0; j < NN_BLOCKS; j++) simdgroup_load(a[j], src + j * 8 * CI + ks * 8, CI);
#pragma unroll
        for (int nt = 0; nt < CO / 8; nt++) {
            simdgroup_half8x8 b;
            simdgroup_load(b, wk + ks * 8 * CO + nt * 8, CO);
#pragma unroll
            for (int j = 0; j < NN_BLOCKS; j++) simdgroup_multiply_accumulate(acc[j][nt], a[j], b, acc[j][nt]);
        }
    }
}

template <int CI, int CO, bool RELU>
kernel void nn_conv(constant Conv& s [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NT = CO / 8;
    threadgroup float scratch[NN_GROUPS][64];
    int x0 = int(tg.x) * NN_ROW, y = int(tg.y) * NN_GROUPS + sg;
    if (y >= s.h2) return;
    simdgroup_matrix<NN_ACC, 8, 8> acc[NN_BLOCKS][NT];
    for (int nt = 0; nt < NT; nt++) {
        simdgroup_float8x8 b;
        simdgroup_load(b, s.bias + nt * 8, CO);
        for (int j = 0; j < NN_BLOCKS; j++) {
            acc[j][nt].thread_elements()[0] = NN_ACC(b.thread_elements()[0]);
            acc[j][nt].thread_elements()[1] = NN_ACC(b.thread_elements()[1]);
        }
    }
    for (int k = 0; k < 9; k++) {
        int dx = (k % 3 - 1) * s.dilation, dy = (k / 3 - 1) * s.dilation;
        long at = (long(y + NN_PAD + dy) * s.pw + x0 + NN_PAD + dx) * CI;
        device const half* wk = s.w + k * CI * CO;
        nn_taps<CI, CO>(acc, s.src + at, wk);
        if (s.add) nn_taps<CI, CO>(acc, s.add + at, wk);
    }
    for (int j = 0; j < NN_BLOCKS; j++) {
        int xb = x0 + j * 8;
        if (xb >= s.w2) break;
        long out = (long(y + NN_PAD) * s.pw + xb + NN_PAD) * CO;
        bool whole = xb + 8 <= s.w2;
        for (int nt = 0; nt < NT; nt++) {
            if (RELU) {
                acc[j][nt].thread_elements()[0] = max(acc[j][nt].thread_elements()[0], NN_ACC(0));
                acc[j][nt].thread_elements()[1] = max(acc[j][nt].thread_elements()[1], NN_ACC(0));
            }
            if (whole) {
                if (RELU) {
                    simdgroup_half8x8 h;
                    h.thread_elements()[0] = half(acc[j][nt].thread_elements()[0]);
                    h.thread_elements()[1] = half(acc[j][nt].thread_elements()[1]);
                    simdgroup_store(h, (device half*)s.dst + out + nt * 8, CO);
                } else {
                    simdgroup_float8x8 f;
                    f.thread_elements()[0] = float(acc[j][nt].thread_elements()[0]);
                    f.thread_elements()[1] = float(acc[j][nt].thread_elements()[1]);
                    simdgroup_store(f, (device float*)s.dst + out + nt * 8, CO);
                }
                continue;
            }
            // The picture's right edge: only its pixels, so the border stays zero.
            simdgroup_float8x8 f;
            f.thread_elements()[0] = float(acc[j][nt].thread_elements()[0]);
            f.thread_elements()[1] = float(acc[j][nt].thread_elements()[1]);
            simdgroup_store(f, &scratch[sg][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = lane; e < 64; e += 32) {
                int p = e / 8, c = e % 8;
                if (xb + p >= s.w2) continue;
                long o = out + p * CO + nt * 8 + c;
                if (RELU)
                    ((device half*)s.dst)[o] = half(scratch[sg][e]);
                else
                    ((device float*)s.dst)[o] = scratch[sg][e];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define NN_CONV(CI, CO, RELU, NAME)                                                                       \
    template [[host_name(NAME)]] kernel void nn_conv<CI, CO, RELU>(                                     \
        constant Conv & s [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],                    \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]);

// The layers the networks have: nn_conv_{ci}_{co}, with ReLU, or _out without.
NN_CONV(16, 32, true, "nn_conv_16_32")
NN_CONV(32, 32, true, "nn_conv_32_32")
NN_CONV(32, 8, false, "nn_conv_32_8_out")
NN_CONV(16, 48, true, "nn_conv_16_48")
NN_CONV(48, 48, true, "nn_conv_48_48")
NN_CONV(48, 16, false, "nn_conv_48_16_out")
NN_CONV(16, 16, true, "nn_conv_16_16")
NN_CONV(16, 8, false, "nn_conv_16_8_out")

// Winograd F(2x2, 3x3) (Lavin and Gray, 2015) for the middle layers (C -> C, ReLU): each
// 2x2 of outputs from a 4x4 of inputs, 16 products a channel pair where the direct
// layer has 36. With dilation d, a tile's samples are d apart, so tiles interleave:
// tile (bx, by) at offset (ox, oy) < d has its top-left output at (bx * 2d + ox,
// by * 2d + oy). A threadgroup takes 8 * NN_WT tiles of a row of tiles, at one offset (so
// they're 2d apart, a matrix's rows at a fixed stride).
//
// 1. The threads transform the inputs: V = Bᵀ d B, each tile and channel, into threadgroup
//    memory as [element][tile][channel] half floats.
// 2. Each SIMD group owns NN_WN of the output channels' 8-wide blocks: for each of the 16
//    elements, M = V (8 tiles x C) times U (the weights transformed on the CPU: C x C),
//    NN_WE elements at a time, each folded into the four outputs (Y = Aᵀ M A) as it's done.
// 3. Bias, ReLU and half floats out, as the direct layer.
#ifndef NN_WE
#define NN_WE 4
#endif
#ifndef NN_WN
#define NN_WN 2
#endif
// Sets of 8 tiles a threadgroup (each weight matrix used for them all). 2 is a little
// faster undilated but slower dilated, whose last threadgroups in a row are part empty.
#ifndef NN_WT
#define NN_WT 1
#endif

struct Wino {
    device const half* src;
    device half* dst;
    device const half* u;  // [element][ci][co]
    device const float* bias;
    int w2, h2, pw, dilation;
};

// Aᵀ's entries: row o (output), column e (element).
constant float WINO_AT[2][4] = {{1, 1, 1, 0}, {0, 1, -1, -1}};

template <int C>
kernel void nn_wino(constant Wino& s [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],
                    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int KS = C / 8, GROUPS = C / 8 / NN_WN, THREADS = GROUPS * 32, T = 8 * NN_WT;
    threadgroup half v[16 * T * C];
    threadgroup float scratch[GROUPS][64];
    int d = s.dilation;
    int ox = int(tg.x) % d, oy = int(tg.y) % d;
    int bx0 = (int(tg.x) / d) * T;
    int y0 = (int(tg.y) / d) * 2 * d + oy;

    // 1. The inputs' transforms (zero for tiles past the picture).
    // Four channels a thread at a time.
    for (int i = tid; i < T * C / 4; i += THREADS) {
        int t = i / (C / 4), c = (i % (C / 4)) * 4;
        int x0 = (bx0 + t) * 2 * d + ox;
        float4 p[4][4];
        if (x0 < s.w2 && y0 < s.h2) {
            for (int iy = 0; iy < 4; iy++)
                for (int ix = 0; ix < 4; ix++)
                    p[iy][ix] = float4(*(device const half4*)(s.src +
                        (long(y0 + (iy - 1) * d + NN_PAD) * s.pw + x0 + (ix - 1) * d + NN_PAD) * C + c));
        } else {
            for (int iy = 0; iy < 4; iy++)
                for (int ix = 0; ix < 4; ix++) p[iy][ix] = 0.0f;
        }
        float4 q[4][4];
        for (int ix = 0; ix < 4; ix++) {
            q[0][ix] = p[0][ix] - p[2][ix];
            q[1][ix] = p[1][ix] + p[2][ix];
            q[2][ix] = p[2][ix] - p[1][ix];
            q[3][ix] = p[1][ix] - p[3][ix];
        }
        for (int ey = 0; ey < 4; ey++) {
            threadgroup half4* o = (threadgroup half4*)(v + (ey * 4 * T + t) * C + c);
            constexpr int STEP = T * C / 4;
            o[0 * STEP] = half4(q[ey][0] - q[ey][2]);
            o[1 * STEP] = half4(q[ey][1] + q[ey][2]);
            o[2 * STEP] = half4(q[ey][2] - q[ey][1]);
            o[3 * STEP] = half4(q[ey][1] - q[ey][3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. The products, folded into the outputs (started from the bias).
    simdgroup_float8x8 y[4][NN_WN][NN_WT];
#pragma unroll
    for (int n = 0; n < NN_WN; n++) {
        simdgroup_float8x8 b;
        simdgroup_load(b, s.bias + (sg * NN_WN + n) * 8, C);
#pragma unroll
        for (int o = 0; o < 4; o++)
#pragma unroll
            for (int w = 0; w < NN_WT; w++) y[o][n][w] = b;
    }
#pragma unroll
    for (int e0 = 0; e0 < 16; e0 += NN_WE) {
        simdgroup_float8x8 m[NN_WE][NN_WN][NN_WT];
#pragma unroll
        for (int j = 0; j < NN_WE; j++)
#pragma unroll
            for (int n = 0; n < NN_WN; n++)
#pragma unroll
                for (int w = 0; w < NN_WT; w++) m[j][n][w] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
#pragma unroll
            for (int j = 0; j < NN_WE; j++) {
                simdgroup_half8x8 a[NN_WT];
#pragma unroll
                for (int w = 0; w < NN_WT; w++) simdgroup_load(a[w], v + ((e0 + j) * T + w * 8) * C + ks * 8, C);
#pragma unroll
                for (int n = 0; n < NN_WN; n++) {
                    simdgroup_half8x8 b;
                    simdgroup_load(b, s.u + ((e0 + j) * C + ks * 8) * C + (sg * NN_WN + n) * 8, C);
#pragma unroll
                    for (int w = 0; w < NN_WT; w++) simdgroup_multiply_accumulate(m[j][n][w], a[w], b, m[j][n][w]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NN_WE; j++) {
            int e = e0 + j, ey = e / 4, ex = e % 4;
#pragma unroll
            for (int o = 0; o < 4; o++) {
                float a = WINO_AT[o / 2][ey] * WINO_AT[o % 2][ex];
                if (a == 0.0f) continue;
#pragma unroll
                for (int n = 0; n < NN_WN; n++)
#pragma unroll
                    for (int w = 0; w < NN_WT; w++) {
                        y[o][n][w].thread_elements()[0] += a * m[j][n][w].thread_elements()[0];
                        y[o][n][w].thread_elements()[1] += a * m[j][n][w].thread_elements()[1];
                    }
            }
        }
    }

    // 3. Out: output (o / 2, o % 2) of each tile, d apart; the tiles 2d apart.
    for (int o = 0; o < 4; o++)
    for (int w = 0; w < NN_WT; w++) {
        int yo = y0 + (o / 2) * d, xo = (bx0 + w * 8) * 2 * d + ox + (o % 2) * d;
        if (yo >= s.h2) continue;
        bool whole = xo + 7 * 2 * d < s.w2;
        long at = (long(yo + NN_PAD) * s.pw + xo + NN_PAD) * C;
        for (int n = 0; n < NN_WN; n++) {
            int nt = sg * NN_WN + n;
            simdgroup_half8x8 h;
            h.thread_elements()[0] = half(max(y[o][n][w].thread_elements()[0], 0.0f));
            h.thread_elements()[1] = half(max(y[o][n][w].thread_elements()[1], 0.0f));
            if (whole) {
                simdgroup_store(h, s.dst + at + nt * 8, 2 * d * C);
                continue;
            }
            simdgroup_float8x8 f;
            f.thread_elements()[0] = float(h.thread_elements()[0]);
            f.thread_elements()[1] = float(h.thread_elements()[1]);
            simdgroup_store(f, &scratch[sg][0], 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = lane; i < 64; i += 32) {
                int t = i / 8, c = i % 8;
                if (xo + t * 2 * d < s.w2) s.dst[at + long(t) * 2 * d * C + nt * 8 + c] = half(scratch[sg][i]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define NN_WINO(C, NAME)                                                                                  \
    template [[host_name(NAME)]] kernel void nn_wino<C>(                                                \
        constant Wino & s [[buffer(0)]], uint2 tg [[threadgroup_position_in_grid]],                    \
        ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]],         \
        ushort tid [[thread_index_in_threadgroup]]);

NN_WINO(32, "nn_wino_32")
NN_WINO(48, "nn_wino_48")
