// Frame interpolation without a network (scripts/interp-train/interp.py is the same in
// NumPy, and scores it): the frame at t between frames A (t = 0) and B (t = 1), from the
// GPU's optical flow both ways (src/oflow.rs).
//
//   1. The flow from the new frame back to each, Super SloMo's approximation (the motion
//      the same through the gap): F_t0 = -(1-t) t F_01 + t^2 F_10, F_t1 = (1-t)^2 F_01 -
//      t (1-t) F_10.
//   2. Each frame sampled there, bilinear.
//   3. Weighted by nearness in time and by how far the flow there agrees with the flow
//      back (where it doesn't, the pixel's hidden in the other frame, or the flow's wrong),
//      and blended; where neither's trusted, the plain blend of the two.
//
// Frames are RGBA8, RGB10A2 (R in the low bits) or RGBA half floats, all one size and
// pitch. Flow is the hardware's (int16 x, y in S10.5 pixels of the picture it was found
// on, a vector a grid cell), spread bilinearly with cell centres as pixel centres.
//
// Also `grey_plane`: a frame's luma at the flow's size (area average), for the hardware.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

struct Frame {
    unsigned long long ptr;
    int pitch, w, h;
    int pixel;  // 0 RGBA8, 1 RGB10A2, 2 RGBA half
};

struct Flow {
    unsigned long long ptr;
    int pitch, gw, gh;  // vectors a row and rows
    float cell_x, cell_y;  // frame pixels a grid cell
    float scale_x, scale_y;  // frame pixels a pixel of the flow's picture
};

struct Interp {
    Frame a, b, out;
    Flow f01, f10;
    float t, sigma;
};

__device__ __forceinline__ float4 load(const Frame& f, int x, int y) {
    x = min(max(x, 0), f.w - 1);
    y = min(max(y, 0), f.h - 1);
    const unsigned char* row = (const unsigned char*)f.ptr + (long long)y * f.pitch;
    if (f.pixel == 0) {
        uchar4 p = ((const uchar4*)row)[x];
        return make_float4(p.x, p.y, p.z, p.w);
    }
    if (f.pixel == 1) {
        unsigned int p = ((const unsigned int*)row)[x];
        return make_float4(p & 1023, (p >> 10) & 1023, (p >> 20) & 1023, p >> 30);
    }
    const __half* p = (const __half*)row + 4 * x;
    return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
}

__device__ __forceinline__ void store(const Frame& f, int x, int y, float4 v) {
    unsigned char* row = (unsigned char*)f.ptr + (long long)y * f.pitch;
    if (f.pixel == 0) {
        ((uchar4*)row)[x] = make_uchar4(
            (unsigned char)fminf(fmaxf(rintf(v.x), 0.f), 255.f), (unsigned char)fminf(fmaxf(rintf(v.y), 0.f), 255.f),
            (unsigned char)fminf(fmaxf(rintf(v.z), 0.f), 255.f), (unsigned char)fminf(fmaxf(rintf(v.w), 0.f), 255.f));
    } else if (f.pixel == 1) {
        unsigned int r = (unsigned int)fminf(fmaxf(rintf(v.x), 0.f), 1023.f);
        unsigned int g = (unsigned int)fminf(fmaxf(rintf(v.y), 0.f), 1023.f);
        unsigned int b = (unsigned int)fminf(fmaxf(rintf(v.z), 0.f), 1023.f);
        unsigned int a = (unsigned int)fminf(fmaxf(rintf(v.w), 0.f), 3.f);
        ((unsigned int*)row)[x] = r | (g << 10) | (b << 20) | (a << 30);
    } else {
        __half* p = (__half*)row + 4 * x;
        p[0] = __float2half(v.x);
        p[1] = __float2half(v.y);
        p[2] = __float2half(v.z);
        p[3] = __float2half(v.w);
    }
}

__device__ __forceinline__ float4 lerp4(float4 a, float4 b, float t) {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

// Bilinear, edges held.
__device__ float4 sample(const Frame& f, float x, float y) {
    x = fminf(fmaxf(x, 0.f), (float)(f.w - 1));
    y = fminf(fmaxf(y, 0.f), (float)(f.h - 1));
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    float ax = x - x0, ay = y - y0;
    float4 top = lerp4(load(f, x0, y0), load(f, x0 + 1, y0), ax);
    float4 bottom = lerp4(load(f, x0, y0 + 1), load(f, x0 + 1, y0 + 1), ax);
    return lerp4(top, bottom, ay);
}

__device__ __forceinline__ float2 vec(const Flow& f, int gx, int gy) {
    gx = min(max(gx, 0), f.gw - 1);
    gy = min(max(gy, 0), f.gh - 1);
    short2 v = ((const short2*)((const unsigned char*)f.ptr + (long long)gy * f.pitch))[gx];
    return make_float2(v.x * (f.scale_x / 32.f), v.y * (f.scale_y / 32.f));
}

// The flow at frame pixel (x, y), in frame pixels.
__device__ float2 flow_at(const Flow& f, float x, float y) {
    float gx = (x + 0.5f) / f.cell_x - 0.5f, gy = (y + 0.5f) / f.cell_y - 0.5f;
    gx = fminf(fmaxf(gx, 0.f), (float)(f.gw - 1));
    gy = fminf(fmaxf(gy, 0.f), (float)(f.gh - 1));
    int x0 = (int)floorf(gx), y0 = (int)floorf(gy);
    float ax = gx - x0, ay = gy - y0;
    float2 a = vec(f, x0, y0), b = vec(f, x0 + 1, y0), c = vec(f, x0, y0 + 1), d = vec(f, x0 + 1, y0 + 1);
    float2 top = make_float2(a.x + (b.x - a.x) * ax, a.y + (b.y - a.y) * ax);
    float2 bottom = make_float2(c.x + (d.x - c.x) * ax, c.y + (d.y - c.y) * ax);
    return make_float2(top.x + (bottom.x - top.x) * ay, top.y + (bottom.y - top.y) * ay);
}

// How far going forward from (x, y), then back, misses (x, y).
__device__ float disagreement(const Flow& fwd, const Flow& back, float x, float y) {
    float2 f = flow_at(fwd, x, y);
    float2 r = flow_at(back, x + f.x, y + f.y);
    return hypotf(f.x + r.x, f.y + r.y);
}

extern "C" __global__ void interp_blend(Interp p) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= p.out.w || y >= p.out.h) return;
    float t = p.t;
    float2 f01 = flow_at(p.f01, x, y), f10 = flow_at(p.f10, x, y);
    float ax = x + (-(1.f - t) * t * f01.x + t * t * f10.x);
    float ay = y + (-(1.f - t) * t * f01.y + t * t * f10.y);
    float bx = x + ((1.f - t) * (1.f - t) * f01.x - t * (1.f - t) * f10.x);
    float by = y + ((1.f - t) * (1.f - t) * f01.y - t * (1.f - t) * f10.y);
    float4 sa = sample(p.a, ax, ay), sb = sample(p.b, bx, by);
    float ea = disagreement(p.f01, p.f10, ax, ay) / p.sigma;
    float eb = disagreement(p.f10, p.f01, bx, by) / p.sigma;
    float wa = (1.f - t) * __expf(-ea * ea), wb = t * __expf(-eb * eb);
    if (wa + wb < 1e-3f) {
        wa = 1.f - t;
        wb = t;
    }
    float k = 1.f / (wa + wb);
    float4 o = make_float4((wa * sa.x + wb * sb.x) * k, (wa * sa.y + wb * sb.y) * k, (wa * sa.z + wb * sb.z) * k,
                           (wa * sa.w + wb * sb.w) * k);
    store(p.out, x, y, o);
}

struct Grey {
    Frame src;
    unsigned long long dst;
    int dst_pitch, dw, dh;
};

// Values as stored to 0..1 for luma: 8 and 10-bit are encoded already; half floats are
// linear (scRGB), so given a 2.4 gamma, clamped to SDR white.
__device__ __forceinline__ float3 encoded(const Frame& f, float4 v) {
    if (f.pixel == 0) return make_float3(v.x / 255.f, v.y / 255.f, v.z / 255.f);
    if (f.pixel == 1) return make_float3(v.x / 1023.f, v.y / 1023.f, v.z / 1023.f);
    return make_float3(powf(fminf(fmaxf(v.x, 0.f), 1.f), 1.f / 2.4f), powf(fminf(fmaxf(v.y, 0.f), 1.f), 1.f / 2.4f),
                       powf(fminf(fmaxf(v.z, 0.f), 1.f), 1.f / 2.4f));
}

extern "C" __global__ void grey_plane(Grey g) {
    int x = blockIdx.x * 16 + threadIdx.x, y = blockIdx.y * 16 + threadIdx.y;
    if (x >= g.dw || y >= g.dh) return;
    // The frame pixels this one covers (at least the nearest).
    float sx = (float)g.src.w / g.dw, sy = (float)g.src.h / g.dh;
    int x0 = (int)floorf(x * sx), x1 = max(x0 + 1, (int)ceilf((x + 1) * sx));
    int y0 = (int)floorf(y * sy), y1 = max(y0 + 1, (int)ceilf((y + 1) * sy));
    float sum = 0.f;
    int n = 0;
    for (int j = y0; j < y1; j++)
        for (int i = x0; i < x1; i++) {
            float3 c = encoded(g.src, load(g.src, i, j));
            sum += 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            n++;
        }
    unsigned char* row = (unsigned char*)g.dst + (long long)y * g.dst_pitch;
    row[x] = (unsigned char)fminf(fmaxf(rintf(sum / n * 255.f), 0.f), 255.f);
}
