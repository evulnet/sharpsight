// Frame generation on Metal: our own optical flow (in place of NVIDIA's flow hardware) and
// ss-cuda's interp.cu, ported.
//
// The flow is Dense Inverse Search's (Kroeger et al., 2016) without its variational
// refinement: on a pyramid of each frame's grey, coarse to fine, each 8x8 patch (on a grid
// `stride` apart) finds where it went by inverse-compositional Gauss-Newton, starting from
// the level above's motion; brightness changes are taken out by matching the patches with
// their means removed, and a patch whose match came out worse than where it started keeps
// the start. Then each pixel takes the patches over it, weighted by how well each one's
// motion matches there. The finest level's motion goes out as the flow hardware's does
// (int16 x, y in S10.5 pixels of the grey picture, a vector a grid cell), so the blend
// below is interp.cu's line for line.

#define FLOW_PATCH 8

struct Frame {
    device uchar* ptr;
    int pitch, w, h;
    int pixel;  // 0 RGBA8, 1 RGB10A2, 2 RGBA half
};

static inline float4 frame_load(Frame f, int x, int y) {
    x = min(max(x, 0), f.w - 1);
    y = min(max(y, 0), f.h - 1);
    device const uchar* row = f.ptr + long(y) * f.pitch;
    if (f.pixel == 0) {
        uchar4 p = ((device const uchar4*)row)[x];
        return float4(p);
    }
    if (f.pixel == 1) {
        uint p = ((device const uint*)row)[x];
        return float4(p & 1023, (p >> 10) & 1023, (p >> 20) & 1023, p >> 30);
    }
    return float4(((device const half4*)row)[x]);
}

static inline void frame_store(Frame f, int x, int y, float4 v) {
    device uchar* row = f.ptr + long(y) * f.pitch;
    if (f.pixel == 0) {
        ((device uchar4*)row)[x] = uchar4(clamp(rint(v), 0.f, 255.f));
    } else if (f.pixel == 1) {
        uint r = uint(clamp(rint(v.x), 0.f, 1023.f)), g = uint(clamp(rint(v.y), 0.f, 1023.f));
        uint b = uint(clamp(rint(v.z), 0.f, 1023.f)), a = uint(clamp(rint(v.w), 0.f, 3.f));
        ((device uint*)row)[x] = r | (g << 10) | (b << 20) | (a << 30);
    } else {
        ((device half4*)row)[x] = half4(v);
    }
}

// ---- The grey pyramid ----

struct GreyLevel {
    Frame src;
    device float* dst;  // rows `dw` long, 0 to 255
    int dw, dh;
};

// Values as stored to 0..1 for luma (interp.cu's `encoded`): 8 and 10-bit are encoded
// already; half floats are linear (scRGB), so given a 2.4 gamma, clamped to SDR white.
static inline float3 frame_encoded(Frame f, float4 v) {
    if (f.pixel == 0) return v.xyz / 255.f;
    if (f.pixel == 1) return v.xyz / 1023.f;
    return pow(clamp(v.xyz, 0.f, 1.f), 1.f / 2.4f);
}

// The frame's luma, area-averaged to the pyramid's base (interp.cu's grey_plane, unrounded).
kernel void flow_grey(constant GreyLevel& g [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= g.dw || y >= g.dh) return;
    float sx = float(g.src.w) / g.dw, sy = float(g.src.h) / g.dh;
    int x0 = int(floor(x * sx)), x1 = max(x0 + 1, int(ceil((x + 1) * sx)));
    int y0 = int(floor(y * sy)), y1 = max(y0 + 1, int(ceil((y + 1) * sy)));
    float sum = 0.f;
    int n = 0;
    for (int j = y0; j < y1; j++)
        for (int i = x0; i < x1; i++) {
            float3 c = frame_encoded(g.src, frame_load(g.src, i, j));
            sum += 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            n++;
        }
    g.dst[y * g.dw + x] = sum / n * 255.f;
}

struct Down {
    device const float* src;
    device float* dst;
    int sw, sh, dw, dh;
};

// Half the size: each 2x2 averaged (edges held).
kernel void flow_down(constant Down& d [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= d.dw || y >= d.dh) return;
    int x0 = min(2 * x, d.sw - 1), x1 = min(2 * x + 1, d.sw - 1);
    int y0 = min(2 * y, d.sh - 1), y1 = min(2 * y + 1, d.sh - 1);
    d.dst[y * d.dw + x] =
        0.25f * (d.src[y0 * d.sw + x0] + d.src[y0 * d.sw + x1] + d.src[y1 * d.sw + x0] + d.src[y1 * d.sw + x1]);
}

// ---- The flow ----

static inline float level_at(device const float* p, int w, int h, int x, int y) {
    return p[min(max(y, 0), h - 1) * w + min(max(x, 0), w - 1)];
}

// Bilinear, edges held.
static inline float level_sample(device const float* p, int w, int h, float x, float y) {
    x = clamp(x, 0.f, float(w - 1));
    y = clamp(y, 0.f, float(h - 1));
    int x0 = int(x), y0 = int(y);
    float ax = x - x0, ay = y - y0;
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float top = mix(p[y0 * w + x0], p[y0 * w + x1], ax);
    float bottom = mix(p[y1 * w + x0], p[y1 * w + x1], ax);
    return mix(top, bottom, ay);
}

static inline float2 dense_sample(device const float2* f, int w, int h, float x, float y) {
    x = clamp(x, 0.f, float(w - 1));
    y = clamp(y, 0.f, float(h - 1));
    int x0 = int(x), y0 = int(y);
    float ax = x - x0, ay = y - y0;
    int x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
    float2 top = mix(f[y0 * w + x0], f[y0 * w + x1], ax);
    float2 bottom = mix(f[y1 * w + x0], f[y1 * w + x1], ax);
    return mix(top, bottom, ay);
}

struct Search {
    device const float* a;  // this level of the frame the motion's from, and to
    device const float* b;
    int w, h;
    device const float2* prev;  // the level above's motion (dense, its pixels), or null
    int pw, ph;
    device float2* patches;  // each patch's motion
    int gw, gh, stride, iters;
};

static inline int patch_start(int i, int stride, int size) {
    return min(i * stride, size - FLOW_PATCH);
}

kernel void flow_search(constant Search& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    if (int(gid.x) >= s.gw || int(gid.y) >= s.gh) return;
    int px = patch_start(gid.x, s.stride, s.w), py = patch_start(gid.y, s.stride, s.h);
    float2 u = 0.f;
    if (s.prev) {
        // The patch's middle on the level above, in its pixels (centres at whole numbers).
        float cx = (px + FLOW_PATCH * 0.5f) * 0.5f - 0.5f, cy = (py + FLOW_PATCH * 0.5f) * 0.5f - 0.5f;
        u = 2.f * dense_sample(s.prev, s.pw, s.ph, cx, cy);
    }
    // The patch's gradients, with their means taken out (as the differences' will be).
    float gx = 0.f, gy = 0.f, gxx = 0.f, gxy = 0.f, gyy = 0.f;
    for (int j = 0; j < FLOW_PATCH; j++)
        for (int i = 0; i < FLOW_PATCH; i++) {
            int x = px + i, y = py + j;
            float ix = 0.5f * (level_at(s.a, s.w, s.h, x + 1, y) - level_at(s.a, s.w, s.h, x - 1, y));
            float iy = 0.5f * (level_at(s.a, s.w, s.h, x, y + 1) - level_at(s.a, s.w, s.h, x, y - 1));
            gx += ix;
            gy += iy;
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
        }
    const float n = FLOW_PATCH * FLOW_PATCH;
    float hxx = gxx - gx * gx / n, hxy = gxy - gx * gy / n, hyy = gyy - gy * gy / n;
    float det = hxx * hyy - hxy * hxy;
    float2 start = u;
    float first = -1.f, err = 0.f;
    // Flat patches (no texture to follow) keep where they started.
    if (det > 1e-4f * (hxx + hyy) * (hxx + hyy) + 1e-3f) {
        for (int it = 0; it <= s.iters; it++) {
            float sd = 0.f, sdd = 0.f, bx = 0.f, by = 0.f;
            for (int j = 0; j < FLOW_PATCH; j++)
                for (int i = 0; i < FLOW_PATCH; i++) {
                    int x = px + i, y = py + j;
                    float d = level_sample(s.b, s.w, s.h, x + u.x, y + u.y) - s.a[y * s.w + x];
                    float ix = 0.5f * (level_at(s.a, s.w, s.h, x + 1, y) - level_at(s.a, s.w, s.h, x - 1, y));
                    float iy = 0.5f * (level_at(s.a, s.w, s.h, x, y + 1) - level_at(s.a, s.w, s.h, x, y - 1));
                    sd += d;
                    sdd += d * d;
                    bx += ix * d;
                    by += iy * d;
                }
            err = sdd - sd * sd / n;
            if (first < 0.f) first = err;
            if (it == s.iters) break;
            bx -= gx * sd / n;
            by -= gy * sd / n;
            float2 du = float2(hyy * bx - hxy * by, hxx * by - hxy * bx) / det;
            u -= du;
            if (dot(du, du) < 1e-4f) {
                it = s.iters - 1;  // settled: one more pass for its error
            }
        }
        if (err > first) u = start;
    }
    s.patches[gid.y * s.gw + gid.x] = u;
}

struct Dense {
    device const float* a;
    device const float* b;
    int w, h;
    device const float2* patches;
    int gw, gh, stride;
    device float2* flow;  // a vector a pixel
};

// Each pixel's motion: the patches over it, each weighted by how well its motion matches
// this pixel (1 / the difference, at most 1).
kernel void flow_densify(constant Dense& d [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= d.w || y >= d.h) return;
    float a = d.a[y * d.w + x];
    float2 sum = 0.f;
    float total = 0.f;
    int i0 = max(0, (x - FLOW_PATCH) / d.stride), i1 = min(d.gw - 1, x / d.stride);
    int j0 = max(0, (y - FLOW_PATCH) / d.stride), j1 = min(d.gh - 1, y / d.stride);
    // The last patch each way is moved in to fit, so it can start before i1's.
    for (int jj = j0; jj <= j1 + 1; jj++) {
        int j = jj > j1 ? d.gh - 1 : jj;
        if (jj > j1 && j1 == d.gh - 1) break;
        int py = patch_start(j, d.stride, d.h);
        if (y < py || y >= py + FLOW_PATCH) continue;
        for (int ii = i0; ii <= i1 + 1; ii++) {
            int i = ii > i1 ? d.gw - 1 : ii;
            if (ii > i1 && i1 == d.gw - 1) break;
            int px = patch_start(i, d.stride, d.w);
            if (x < px || x >= px + FLOW_PATCH) continue;
            float2 u = d.patches[j * d.gw + i];
            float diff = abs(level_sample(d.b, d.w, d.h, x + u.x, y + u.y) - a);
            float wt = 1.f / max(diff, 1.f);
            sum += wt * u;
            total += wt;
        }
    }
    d.flow[y * d.w + x] = total > 0.f ? sum / total : 0.f;
}

struct FlowOut {
    device const float2* flow;
    int w, h;
    device short2* out;
    int pitch;  // bytes
    float scale;  // grey picture pixels a pixel of this level
};

// The finest level's motion as the flow hardware gives it.
kernel void flow_out(constant FlowOut& f [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= f.w || y >= f.h) return;
    float2 v = clamp(rint(f.flow[y * f.w + x] * (f.scale * 32.f)), -32768.f, 32767.f);
    ((device short2*)((device uchar*)f.out + long(y) * f.pitch))[x] = short2(v);
}

// ---- The blend (interp.cu) ----

struct Flow {
    device const uchar* ptr;
    int pitch, gw, gh;  // vectors a row and rows
    float cell_x, cell_y;  // frame pixels a grid cell
    float scale_x, scale_y;  // frame pixels a pixel of the flow's picture
};

struct Interp {
    Frame a, b, out;
    Flow f01, f10;
    float t, sigma;
};

// Bilinear, edges held.
static inline float4 frame_sample(Frame f, float x, float y) {
    x = clamp(x, 0.f, float(f.w - 1));
    y = clamp(y, 0.f, float(f.h - 1));
    int x0 = int(floor(x)), y0 = int(floor(y));
    float ax = x - x0, ay = y - y0;
    float4 top = mix(frame_load(f, x0, y0), frame_load(f, x0 + 1, y0), ax);
    float4 bottom = mix(frame_load(f, x0, y0 + 1), frame_load(f, x0 + 1, y0 + 1), ax);
    return mix(top, bottom, ay);
}

static inline float2 flow_vec(Flow f, int gx, int gy) {
    gx = min(max(gx, 0), f.gw - 1);
    gy = min(max(gy, 0), f.gh - 1);
    short2 v = ((device const short2*)(f.ptr + long(gy) * f.pitch))[gx];
    return float2(v.x * (f.scale_x / 32.f), v.y * (f.scale_y / 32.f));
}

// The flow at frame pixel (x, y), in frame pixels.
static inline float2 flow_at(Flow f, float x, float y) {
    float gx = (x + 0.5f) / f.cell_x - 0.5f, gy = (y + 0.5f) / f.cell_y - 0.5f;
    gx = clamp(gx, 0.f, float(f.gw - 1));
    gy = clamp(gy, 0.f, float(f.gh - 1));
    int x0 = int(floor(gx)), y0 = int(floor(gy));
    float ax = gx - x0, ay = gy - y0;
    float2 top = mix(flow_vec(f, x0, y0), flow_vec(f, x0 + 1, y0), ax);
    float2 bottom = mix(flow_vec(f, x0, y0 + 1), flow_vec(f, x0 + 1, y0 + 1), ax);
    return mix(top, bottom, ay);
}

// How far going forward from (x, y), then back, misses (x, y).
static inline float disagreement(Flow fwd, Flow back, float x, float y) {
    float2 f = flow_at(fwd, x, y);
    float2 r = flow_at(back, x + f.x, y + f.y);
    return length(f + r);
}

kernel void interp_blend(constant Interp& p [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= p.out.w || y >= p.out.h) return;
    float t = p.t;
    float2 f01 = flow_at(p.f01, x, y), f10 = flow_at(p.f10, x, y);
    float2 a = float2(x, y) + (-(1.f - t) * t * f01 + t * t * f10);
    float2 b = float2(x, y) + ((1.f - t) * (1.f - t) * f01 - t * (1.f - t) * f10);
    float4 sa = frame_sample(p.a, a.x, a.y), sb = frame_sample(p.b, b.x, b.y);
    float ea = disagreement(p.f01, p.f10, a.x, a.y) / p.sigma;
    float eb = disagreement(p.f10, p.f01, b.x, b.y) / p.sigma;
    float wa = (1.f - t) * exp(-ea * ea), wb = t * exp(-eb * eb);
    if (wa + wb < 1e-3f) {
        wa = 1.f - t;
        wb = t;
    }
    frame_store(p.out, x, y, (wa * sa + wb * sb) / (wa + wb));
}

struct FrameCopy {
    device const uint* src;
    device uint* dst;
    uint n;  // 4-byte words
};

kernel void frame_copy(constant FrameCopy& c [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.y * 65536u + gid.x;
    if (i < c.n) c.dst[i] = c.src[i];
}
