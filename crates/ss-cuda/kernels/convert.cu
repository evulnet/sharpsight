// Sharpsight's colour conversion: any planar or semi-planar YUV picture (8 to 16 bits,
// 4:2:0, 4:2:2 or 4:4:4) to RGBA, for Video Super Resolution (8 bits) or the display
// (16 bits). Compiled to PTX by scripts/build-kernels.ps1; the PTX is in the repo, so
// building Sharpsight doesn't need the CUDA toolkit.
//
// The host works out the matrix (BT.601, 709, 2020...), the range and the bit depth, and
// folds them into `Yuv.m` and `Yuv.off`, so this only has to read, upsample and multiply.

#include <stdint.h>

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

__device__ __forceinline__ void rgb_at(const Yuv& p, int x, int y, float rgb[3]) {
    float yv = sample(p.y, p.pitch_y, x, y, p.bytes, 1, 0) * p.scale;
    float u, v;
    uv_at(p, x, y, &u, &v);
    float c[3] = {yv - p.off[0], u * p.scale - p.off[1], v * p.scale - p.off[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.m[i * 3] * c[0] + p.m[i * 3 + 1] * c[1] + p.m[i * 3 + 2] * c[2];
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

// To 16-bit RGBA (alpha full), for the display.
extern "C" __global__ void yuv_to_rgba16(Yuv p, unsigned long long out, int out_pitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    ushort4 o;
    o.x = (unsigned short)fminf(fmaxf(rgb[0] * 65535.0f + 0.5f, 0.0f), 65535.0f);
    o.y = (unsigned short)fminf(fmaxf(rgb[1] * 65535.0f + 0.5f, 0.0f), 65535.0f);
    o.z = (unsigned short)fminf(fmaxf(rgb[2] * 65535.0f + 0.5f, 0.0f), 65535.0f);
    o.w = 65535;
    *(ushort4*)((unsigned char*)out + (long long)y * out_pitch + x * 8) = o;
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
