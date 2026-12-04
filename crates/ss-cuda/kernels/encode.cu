// Getting an enhanced picture ready for the GPU's encoder, for exporting: the sharpening and
// film grain the display adds (as video.wgsl draws them), then RGB to YUV 4:2:0 (NV12, or
// P010 for 10 bits), limited range, BT.709 (or BT.2020 for HDR10), chroma sited left as
// H.264, HEVC and AV1 expect it.
//
// Pictures in are packed: 8 bits a colour (RGBA), 10 (R in the low bits, then G, B, and 2
// bits of alpha) or half floats (RGBA): `format` 0, 1 or 2.

#include <cuda_fp16.h>

struct Look {
    float sharpen; // 0 to 1
    float grain;   // 0 to 1
    unsigned seed; // a number for the video frame (the grain changes when it does)
};

__device__ inline float3 load(const unsigned char* pic, int pitch, int w, int h, int x, int y, int format) {
    x = min(max(x, 0), w - 1);
    y = min(max(y, 0), h - 1);
    const unsigned char* row = pic + (long long)y * pitch;
    if (format == 0) {
        uchar4 c = ((const uchar4*)row)[x];
        return make_float3(c.x / 255.0f, c.y / 255.0f, c.z / 255.0f);
    }
    if (format == 1) {
        unsigned v = ((const unsigned*)row)[x];
        return make_float3((v & 1023u) / 1023.0f, ((v >> 10) & 1023u) / 1023.0f, ((v >> 20) & 1023u) / 1023.0f);
    }
    const __half2* p = (const __half2*)(row + x * 8);
    float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
    return make_float3(a.x, a.y, b.x);
}

// video.wgsl's hash: different every pixel and every frame, 0 to 1.
__device__ inline float noise(unsigned x, unsigned y, unsigned frame, unsigned channel) {
    unsigned h = x * 0x8da6b343u ^ y * 0xd8163841u ^ frame * 0xcb1ab31fu ^ channel * 0x165667b1u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return (float)(h & 0xffffffu) / 16777216.0f;
}

__device__ inline float value_noise(float px, float py, float cell, unsigned seed, unsigned channel) {
    float qx = px / cell, qy = py / cell;
    float ix = floorf(qx), iy = floorf(qy);
    float fx = qx - ix, fy = qy - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx), uy = fy * fy * (3.0f - 2.0f * fy);
    unsigned cx = (unsigned)((int)ix + 4096), cy = (unsigned)((int)iy + 4096);
    float a = noise(cx, cy, seed, channel), b = noise(cx + 1, cy, seed, channel);
    float d = noise(cx, cy + 1, seed, channel), e = noise(cx + 1, cy + 1, seed, channel);
    float top = a + (b - a) * ux, bottom = d + (e - d) * ux;
    return (top + (bottom - top) * uy) * 2.0f - 1.0f;
}

__device__ inline float cas1(float c, float n, float s, float e, float w, float div) {
    float lo = fminf(c, fminf(fminf(n, s), fminf(e, w)));
    float hi = fmaxf(c, fmaxf(fmaxf(n, s), fmaxf(e, w)));
    float room = fminf(lo, 1.0f - fminf(hi, 1.0f));
    float amp = sqrtf(fminf(fmaxf(room / fmaxf(hi, 1.0f / 1024.0f), 0.0f), 1.0f));
    float k = -amp / div;
    return fmaxf((c + (n + s + e + w) * k) / (1.0f + 4.0f * k), 0.0f);
}

// A pixel as the display shows it: sharpened, then grained.
__device__ float3 shown(const unsigned char* pic, int pitch, int w, int h, int x, int y, int format, Look look) {
    x = min(max(x, 0), w - 1);
    y = min(max(y, 0), h - 1);
    float3 c = load(pic, pitch, w, h, x, y, format);
    if (look.sharpen > 0.0f) {
        float3 n = load(pic, pitch, w, h, x, y - 1, format), s = load(pic, pitch, w, h, x, y + 1, format);
        float3 e = load(pic, pitch, w, h, x + 1, y, format), wst = load(pic, pitch, w, h, x - 1, y, format);
        float div = 8.0f + (5.0f - 8.0f) * fminf(look.sharpen, 1.0f);
        c = make_float3(cas1(c.x, n.x, s.x, e.x, wst.x, div), cas1(c.y, n.y, s.y, e.y, wst.y, div),
                        cas1(c.z, n.z, s.z, e.z, wst.z, div));
    }
    if (look.grain > 0.0f) {
        float px = x + 0.5f, py = y + 0.5f;
        float g = 0.55f * (noise((unsigned)px, (unsigned)py, look.seed, 9u) * 2.0f - 1.0f) +
                  0.45f * value_noise(px, py, 2.0f, look.seed, 10u) + 0.35f * value_noise(px, py, 3.0f, look.seed, 11u);
        float l = fminf(c.x, 1.0f) * 0.2126f + fminf(c.y, 1.0f) * 0.7152f + fminf(c.z, 1.0f) * 0.0722f;
        float shape = 0.3f + 2.8f * l * (1.0f - l);
        float add = g * shape * fminf(look.grain, 1.0f) * 0.07f;
        c = make_float3(fmaxf(c.x + add, 0.0f), fmaxf(c.y + add, 0.0f), fmaxf(c.z + add, 0.0f));
    }
    return make_float3(fminf(c.x, 1.0f), fminf(c.y, 1.0f), fminf(c.z, 1.0f));
}

// One thread a 2x2 block: four luma samples and the chroma sample at its top left (sited
// left: the [1 2 1] of the pixels across, averaged over the two rows).
//   ten_bit: P010 (16-bit samples, the value in the top 10 bits), else NV12.
//   dither: for 8 bits, a triangular dither of one step (deeper pictures, or the look's).
extern "C" __global__ void rgb_to_yuv420(unsigned long long src, int src_pitch, int w, int h, int format, Look look,
                                         int hdr, int ten_bit, int dither, unsigned long long y_out, int y_pitch,
                                         unsigned long long uv_out, int uv_pitch) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x, by = blockIdx.y * blockDim.y + threadIdx.y;
    if (bx * 2 >= w || by * 2 >= h) return;
    const unsigned char* pic = (const unsigned char*)src;
    float kr = hdr ? 0.2627f : 0.2126f, kb = hdr ? 0.0593f : 0.0722f, kg = 1.0f - kr - kb;
    float max_code = ten_bit ? 1023.0f : 255.0f, scale = ten_bit ? 4.0f : 1.0f;
    int x0 = bx * 2, y0 = by * 2;
    float3 rows[2][3]; // [row][x-1, x, x+1]
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 3; i++) rows[j][i] = shown(pic, src_pitch, w, h, x0 - 1 + i, y0 + j, format, look);
    for (int j = 0; j < 2; j++) {
        int y = y0 + j;
        if (y >= h) break;
        for (int i = 0; i < 2; i++) {
            int x = x0 + i;
            if (x >= w) break;
            float3 c = rows[j][1 + i];
            float luma = kr * c.x + kg * c.y + kb * c.z;
            float v = (16.0f + 219.0f * luma) * scale;
            if (dither && !ten_bit) v += noise(x, y, look.seed, 20u) + noise(x, y, look.seed, 21u) - 1.0f;
            v = fminf(fmaxf(rintf(v), 0.0f), max_code);
            unsigned char* row = (unsigned char*)y_out + (long long)y * y_pitch;
            if (ten_bit)
                ((unsigned short*)row)[x] = (unsigned short)v << 6;
            else
                row[x] = (unsigned char)v;
        }
    }
    float3 c = make_float3(0.0f, 0.0f, 0.0f);
    float weights[3] = {0.25f, 0.5f, 0.25f};
    int nrows = y0 + 1 < h ? 2 : 1;
    for (int j = 0; j < nrows; j++)
        for (int i = 0; i < 3; i++) {
            float k = weights[i] / nrows;
            c.x += k * rows[j][i].x;
            c.y += k * rows[j][i].y;
            c.z += k * rows[j][i].z;
        }
    float luma = kr * c.x + kg * c.y + kb * c.z;
    float cb = (c.z - luma) / (2.0f * (1.0f - kb)), cr = (c.x - luma) / (2.0f * (1.0f - kr));
    float u = (128.0f + 224.0f * cb) * scale, v = (128.0f + 224.0f * cr) * scale;
    if (dither && !ten_bit) {
        u += noise(bx, by, look.seed, 22u) + noise(bx, by, look.seed, 23u) - 1.0f;
        v += noise(bx, by, look.seed, 24u) + noise(bx, by, look.seed, 25u) - 1.0f;
    }
    u = fminf(fmaxf(rintf(u), 0.0f), max_code);
    v = fminf(fmaxf(rintf(v), 0.0f), max_code);
    unsigned char* row = (unsigned char*)uv_out + (long long)by * uv_pitch;
    if (ten_bit) {
        ((unsigned short*)row)[bx * 2] = (unsigned short)u << 6;
        ((unsigned short*)row)[bx * 2 + 1] = (unsigned short)v << 6;
    } else {
        row[bx * 2] = (unsigned char)u;
        row[bx * 2 + 1] = (unsigned char)v;
    }
}
