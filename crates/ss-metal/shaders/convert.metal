// Sharpsight's colour conversion on Metal: ss-cuda's kernels/convert.cu, ported. Any planar
// or semi-planar YUV picture (8 to 16 bits, 4:2:0, 4:2:2 or 4:4:4) to RGBA. See convert.cu
// for how it works; this follows it line for line, so a change there belongs here too.
//
// The host fills `Yuv` exactly as for CUDA (ss-cuda's YuvPicture::args_bytes), with Metal
// buffers' GPU addresses for the planes.

#include <metal_stdlib>
using namespace metal;

#define TF_GAMMA 1
#define TF_PQ 2
#define TF_HLG 3
#define TF_SRGB 4
#define TF_LINEAR 5

struct Yuv {
    device const uchar* y;
    device const uchar* u;
    device const uchar* v;
    int pitch_y, pitch_c;
    int width, height;
    int bytes;
    int sx, sy;
    int interleaved;
    float scale;
    float hoff, voff;
    float m[9];
    float off[3];
    int manage;
    int in_tf, out_tf;
    int tonemap;
    float g[9];
    float sdr_white;
    float src_peak, dst_peak;
    float hlg_peak;
    float out_scale;
    float cfl;
    float deband;
    int deband_range;
    uint seed;
    uint pad;
    device const float* proxy;
};

static inline float sample(device const uchar* plane, int pitch, int x, int y, int bytes, int step, int index) {
    device const uchar* row = plane + (long)y * pitch;
    if (bytes == 1) return float(row[x * step + index]);
    return float(((device const ushort*)row)[x * step + index]);
}

static inline float chroma(constant Yuv& p, int x, int y, int which) {
    int cw = (p.width + (1 << p.sx) - 1) >> p.sx, ch = (p.height + (1 << p.sy) - 1) >> p.sy;
    x = min(max(x, 0), cw - 1);
    y = min(max(y, 0), ch - 1);
    if (p.interleaved) return sample(p.u, p.pitch_c, x, y, p.bytes, 2, which);
    return sample(which ? p.v : p.u, p.pitch_c, x, y, p.bytes, 1, 0);
}

static inline float noise(uint x, uint y, uint frame, uint channel) {
    uint h = x * 0x8da6b343u ^ y * 0xd8163841u ^ frame * 0xcb1ab31fu ^ channel * 0x165667b1u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    h ^= h >> 12;
    h *= 0x297a2d39u;
    h ^= h >> 15;
    return float(h & 0xffffff) * (1.0f / 16777216.0f);
}

static inline void cubic(float t, thread float* w) {
    float t2 = t * t, t3 = t2 * t;
    w[0] = -0.5f * t3 + t2 - 0.5f * t;
    w[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
    w[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t;
    w[3] = 0.5f * t3 - 0.5f * t2;
}

static inline float luma(constant Yuv& p, int x, int y) {
    x = min(max(x, 0), p.width - 1);
    y = min(max(y, 0), p.height - 1);
    return sample(p.y, p.pitch_y, x, y, p.bytes, 1, 0);
}

static inline float luma_under(constant Yuv& p, int cx, int cy) {
    float s = 0.f, n = 0.f;
    int x0 = cx << p.sx, y0 = cy << p.sy;
    int nx = p.sx ? (p.hoff != 0.0f ? 3 : 2) : 1, ny = p.sy ? (p.voff != 0.0f ? 3 : 2) : 1;
    int bx = nx == 3 ? -1 : 0, by = ny == 3 ? -1 : 0;
    for (int j = 0; j < ny; j++) {
        float wj = ny == 3 && j == 1 ? 2.f : 1.f;
        for (int i = 0; i < nx; i++) {
            float w = wj * (nx == 3 && i == 1 ? 2.f : 1.f);
            s += w * luma(p, x0 + bx + i, y0 + by + j);
            n += w;
        }
    }
    return s / n;
}

static inline float proxy_at(constant Yuv& p, int cx, int cy) {
    if (p.proxy == nullptr) return luma_under(p, cx, cy);
    int cw = (p.width + (1 << p.sx) - 1) >> p.sx, ch = (p.height + (1 << p.sy) - 1) >> p.sy;
    cx = min(max(cx, 0), cw - 1);
    cy = min(max(cy, 0), ch - 1);
    return p.proxy[cy * cw + cx];
}

static void uv_at(constant Yuv& p, int x, int y, thread float* u, thread float* v) {
    if (p.sx == 0 && p.sy == 0) {
        *u = chroma(p, x, y, 0);
        *v = chroma(p, x, y, 1);
        return;
    }
    float fx = p.sx ? (x + 0.5f) / float(1 << p.sx) - 0.5f + p.hoff : float(x);
    float fy = p.sy ? (y + 0.5f) / float(1 << p.sy) - 0.5f + p.voff : float(y);
    int ix = int(floor(fx)), iy = int(floor(fy));
    float wx[4], wy[4];
    cubic(fx - ix, wx);
    cubic(fy - iy, wy);
    float cu[16], cv[16];
    float su = 0.f, sv = 0.f;
    float lo = 1e30f, hi = -1e30f, lo2 = 1e30f, hi2 = -1e30f;
    for (int j = 0; j < 4; j++) {
        float ru = 0.f, rv = 0.f;
        for (int i = 0; i < 4; i++) {
            float a = chroma(p, ix - 1 + i, iy - 1 + j, 0), b = chroma(p, ix - 1 + i, iy - 1 + j, 1);
            cu[j * 4 + i] = a;
            cv[j * 4 + i] = b;
            lo = min(lo, a);
            hi = max(hi, a);
            lo2 = min(lo2, b);
            hi2 = max(hi2, b);
            ru += wx[i] * a;
            rv += wx[i] * b;
        }
        su += wy[j] * ru;
        sv += wy[j] * rv;
    }
    float flat = 1.5f / (255.0f * p.scale);
    if (p.cfl > 0.0f && (hi - lo > flat || hi2 - lo2 > flat)) {
        float l[16], w[16], tw = 0.f, ml = 0.f, mu = 0.f, mv = 0.f, sl = 0.f;
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 4; i++) {
                int k = j * 4 + i;
                l[k] = proxy_at(p, ix - 1 + i, iy - 1 + j);
                sl += wy[j] * wx[i] * l[k];
                w[k] = max(2.0f - fabs(float(ix - 1 + i) - fx), 0.0f) * max(2.0f - fabs(float(iy - 1 + j) - fy), 0.0f);
                tw += w[k];
                ml += w[k] * l[k];
                mu += w[k] * cu[k];
                mv += w[k] * cv[k];
            }
        ml /= tw;
        mu /= tw;
        mv /= tw;
        float vl = 0.f, vu = 0.f, vv = 0.f, clu = 0.f, clv = 0.f;
        for (int k = 0; k < 16; k++) {
            float dl = l[k] - ml, du = cu[k] - mu, dv = cv[k] - mv;
            vl += w[k] * dl * dl;
            vu += w[k] * du * du;
            vv += w[k] * dv * dv;
            clu += w[k] * dl * du;
            clv += w[k] * dl * dv;
        }
        float unit = 1.0f / (255.0f * p.scale);
        float eps = unit * unit;
        vl /= tw;
        vu /= tw;
        vv /= tw;
        clu /= tw;
        clv /= tw;
        float detail = luma(p, x, y) - sl;
        float lo_u = min(min(cu[5], cu[6]), min(cu[9], cu[10]));
        float hi_u = max(max(cu[5], cu[6]), max(cu[9], cu[10]));
        float lo_v = min(min(cv[5], cv[6]), min(cv[9], cv[10]));
        float hi_v = max(max(cv[5], cv[6]), max(cv[9], cv[10]));
        float ru = min(clu * clu / (vl * vu + eps * eps), 1.0f);
        float rv = min(clv * clv / (vl * vv + eps * eps), 1.0f);
        float pu = min(max(su + clu / (vl + eps) * detail, lo_u), hi_u);
        float pv = min(max(sv + clv / (vl + eps) * detail, lo_v), hi_v);
        su += (pu - su) * ru * p.cfl;
        sv += (pv - sv) * rv * p.cfl;
    }
    *u = su;
    *v = sv;
}

static void deband(constant Yuv& p, int x, int y, thread float* yv, thread float* u, thread float* v) {
    float r = float(p.deband_range) * (0.25f + 0.75f * noise(x, y, p.seed, 7));
    float a = 6.2831853f * noise(x, y, p.seed, 8);
    int dx = int(rint(r * cos(a))), dy = int(rint(r * sin(a)));
    if (dx == 0 && dy == 0) return;
    int ox[4] = {dx, -dx, dy, -dy}, oy[4] = {dy, -dy, -dx, dx};
    float thr = p.deband / p.scale;
    float sy = 0.f;
    bool flat = true;
    for (int k = 0; k < 4; k++) {
        float s = luma(p, x + ox[k], y + oy[k]);
        flat = flat && fabs(s - *yv) < thr;
        sy += s;
    }
    if (flat) *yv = sy * 0.25f;
    int cx = x >> p.sx, cy = y >> p.sy;
    float c0u = chroma(p, cx, cy, 0), c0v = chroma(p, cx, cy, 1);
    float su = 0.f, sv = 0.f;
    bool fu = true, fv = true;
    for (int k = 0; k < 4; k++) {
        int qx = cx + (ox[k] >> p.sx), qy = cy + (oy[k] >> p.sy);
        float a2 = chroma(p, qx, qy, 0), b2 = chroma(p, qx, qy, 1);
        fu = fu && fabs(a2 - c0u) < thr;
        fv = fv && fabs(b2 - c0v) < thr;
        su += a2;
        sv += b2;
    }
    if (fu) *u += su * 0.25f - c0u;
    if (fv) *v += sv * 0.25f - c0v;
}

#define PQ_M1 0.1593017578125f
#define PQ_M2 78.84375f
#define PQ_C1 0.8359375f
#define PQ_C2 18.8515625f
#define PQ_C3 18.6875f

static inline float pq_eotf(float e) {
    float p = precise::pow(max(e, 0.0f), 1.0f / PQ_M2);
    return precise::pow(max(p - PQ_C1, 0.0f) / (PQ_C2 - PQ_C3 * p), 1.0f / PQ_M1);
}

static inline float pq_oetf(float y) {
    float p = precise::pow(max(y, 0.0f), PQ_M1);
    return precise::pow((PQ_C1 + PQ_C2 * p) / (1.0f + PQ_C3 * p), PQ_M2);
}

static inline float hlg_inverse_oetf(float e) {
    const float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
    e = max(e, 0.0f);
    return e <= 0.5f ? e * e / 3.0f : (exp((e - c) / a) + b) / 12.0f;
}

static inline float srgb_eotf(float v) {
    return v <= 0.04045f ? v / 12.92f : precise::pow((max(v, 0.0f) + 0.055f) / 1.055f, 2.4f);
}

static inline float srgb_oetf(float v) {
    return v <= 0.0031308f ? v * 12.92f : 1.055f * precise::pow(v, 1.0f / 2.4f) - 0.055f;
}

static void to_linear(constant Yuv& p, thread float* rgb) {
    switch (p.in_tf) {
    case TF_GAMMA:
        for (int i = 0; i < 3; i++) rgb[i] = precise::pow(max(rgb[i], 0.0f), 2.4f);
        break;
    case TF_SRGB:
        for (int i = 0; i < 3; i++) rgb[i] = srgb_eotf(rgb[i]);
        break;
    case TF_PQ:
        for (int i = 0; i < 3; i++) rgb[i] = pq_eotf(rgb[i]) * (10000.0f / p.sdr_white);
        break;
    case TF_HLG: {
        float s[3];
        for (int i = 0; i < 3; i++) s[i] = hlg_inverse_oetf(rgb[i]);
        float ys = 0.2627f * s[0] + 0.6780f * s[1] + 0.0593f * s[2];
        float gamma = 1.2f + 0.42f * log10(p.hlg_peak / 1000.0f);
        float k = p.hlg_peak / p.sdr_white * precise::pow(max(ys, 1e-6f), gamma - 1.0f);
        for (int i = 0; i < 3; i++) rgb[i] = s[i] * k;
        break;
    }
    default:
        break;
    }
}

static inline float eetf(float e, float src, float dst) {
    float x = e / src;
    float maxl = dst / src;
    float ks = 1.5f * maxl - 0.5f;
    if (x <= ks) return e;
    float t = (x - ks) / (1.0f - ks), t2 = t * t, t3 = t2 * t;
    float y = (2.0f * t3 - 3.0f * t2 + 1.0f) * ks + (t3 - 2.0f * t2 + t) * (1.0f - ks) + (-2.0f * t3 + 3.0f * t2) * maxl;
    return min(y, maxl) * src;
}

static void tone_map(constant Yuv& p, thread float* rgb) {
    float m = max(rgb[0], max(rgb[1], rgb[2]));
    if (m <= 0.0f) return;
    float nits = m * p.sdr_white;
    float src = pq_oetf(p.src_peak / 10000.0f), dst = pq_oetf(p.dst_peak / 10000.0f);
    float e = pq_oetf(nits / 10000.0f);
    float mapped = pq_eotf(eetf(e, src, dst)) * 10000.0f;
    float k = mapped / nits;
    for (int i = 0; i < 3; i++) rgb[i] *= k;
}

static void from_linear(constant Yuv& p, thread float* rgb) {
    switch (p.out_tf) {
    case TF_GAMMA:
        for (int i = 0; i < 3; i++) rgb[i] = precise::pow(min(max(rgb[i], 0.0f), 1.0f), 1.0f / 2.4f);
        break;
    case TF_SRGB:
        for (int i = 0; i < 3; i++) rgb[i] = srgb_oetf(min(max(rgb[i], 0.0f), 1.0f));
        break;
    case TF_PQ:
        for (int i = 0; i < 3; i++) rgb[i] = pq_oetf(rgb[i] * (p.sdr_white / 10000.0f));
        break;
    default:
        break;
    }
}

static void manage(constant Yuv& p, thread float* rgb) {
    to_linear(p, rgb);
    float c[3] = {rgb[0], rgb[1], rgb[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.g[i * 3] * c[0] + p.g[i * 3 + 1] * c[1] + p.g[i * 3 + 2] * c[2];
    if (p.tonemap) tone_map(p, rgb);
    from_linear(p, rgb);
    for (int i = 0; i < 3; i++) rgb[i] *= p.out_scale;
}

static inline void rgb_at(constant Yuv& p, int x, int y, thread float* rgb) {
    float yv = sample(p.y, p.pitch_y, x, y, p.bytes, 1, 0);
    float u, v;
    uv_at(p, x, y, &u, &v);
    if (p.deband > 0.0f) deband(p, x, y, &yv, &u, &v);
    float c[3] = {yv * p.scale - p.off[0], u * p.scale - p.off[1], v * p.scale - p.off[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.m[i * 3] * c[0] + p.m[i * 3 + 1] * c[1] + p.m[i * 3 + 2] * c[2];
    if (p.manage) manage(p, rgb);
}

struct ProxyArgs {
    Yuv p;
    device float* out;
};

kernel void luma_proxy(constant ProxyArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int cw = (p.width + (1 << p.sx) - 1) >> p.sx, ch = (p.height + (1 << p.sy) - 1) >> p.sy;
    int x = gid.x, y = gid.y;
    if (x >= cw || y >= ch) return;
    a.out[y * cw + x] = luma_under(p, x, y);
}

struct ToRgbArgs {
    Yuv p;
    device uchar* out;
    int out_pitch;
    float dither;
    uint frame;
    uint pad;
};

kernel void yuv_to_rgba8(constant ToRgbArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int x = gid.x, y = gid.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    uchar4 o;
    for (int i = 0; i < 3; i++) {
        float d = a.dither * (noise(x, y, a.frame, i) + noise(x, y, a.frame, i + 3) - 1.0f);
        o[i] = uchar(min(max(rgb[i] * 255.0f + d + 0.5f, 0.0f), 255.0f));
    }
    o.w = 255;
    *(device uchar4*)(a.out + (long)y * a.out_pitch + x * 4) = o;
}

kernel void yuv_to_rgb10a2(constant ToRgbArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int x = gid.x, y = gid.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    uint o = 3u << 30;
    for (int i = 0; i < 3; i++) {
        float d = a.dither * (noise(x, y, a.frame, i) + noise(x, y, a.frame, i + 3) - 1.0f);
        o |= uint(min(max(rgb[i] * 1023.0f + d + 0.5f, 0.0f), 1023.0f)) << (10 * i);
    }
    *(device uint*)(a.out + (long)y * a.out_pitch + x * 4) = o;
}

kernel void yuv_to_rgbaf16(constant ToRgbArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int x = gid.x, y = gid.y;
    if (x >= p.width || y >= p.height) return;
    float rgb[3];
    rgb_at(p, x, y, rgb);
    *(device half4*)(a.out + (long)y * a.out_pitch + x * 8) = half4(half(rgb[0]), half(rgb[1]), half(rgb[2]), 1.0h);
}

struct ThumbArgs {
    Yuv p;
    device uchar* out;
    int out_pitch;
    int ow, oh;
};

kernel void yuv_to_rgba8_thumb(constant ThumbArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int x = gid.x, y = gid.y;
    if (x >= a.ow || y >= a.oh) return;
    int x0 = x * p.width / a.ow, x1 = max((x + 1) * p.width / a.ow, x0 + 1);
    int y0 = y * p.height / a.oh, y1 = max((y + 1) * p.height / a.oh, y0 + 1);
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
    for (int i = 0; i < 3; i++) o[i] = uchar(min(max(sum[i] / n * 255.0f + 0.5f, 0.0f), 255.0f));
    o.w = 255;
    *(device uchar4*)(a.out + (long)y * a.out_pitch + x * 4) = o;
}

// The signal as decoded, in RGB: rgb_at without the colour stage or debanding.
static inline void signal_at(constant Yuv& p, int x, int y, thread float* rgb) {
    float yv = sample(p.y, p.pitch_y, x, y, p.bytes, 1, 0);
    float u, v;
    uv_at(p, x, y, &u, &v);
    float c[3] = {yv * p.scale - p.off[0], u * p.scale - p.off[1], v * p.scale - p.off[2]};
    for (int i = 0; i < 3; i++) rgb[i] = p.m[i * 3] * c[0] + p.m[i * 3 + 1] * c[1] + p.m[i * 3 + 2] * c[2];
}

struct MeasureArgs {
    Yuv p;
    device atomic_uint* out;
};

// How bright a PQ frame is (convert.cu's measure_pq): each thread an 8x8 block's mean of
// max(R, G, B), from every other sample each way, so single hot pixels don't count. `out`
// is two 32-bit words, zeroed first: the largest mean (a float, compared as bits: they're
// positive) and the sum.
kernel void measure_pq(constant MeasureArgs& a [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    constant Yuv& p = a.p;
    int x0 = gid.x * 8, y0 = gid.y * 8;
    float mean = 0.0f;
    if (x0 < p.width && y0 < p.height) {
        float sum = 0.0f;
        for (int j = 0; j < 8; j += 2)
            for (int i = 0; i < 8; i += 2) {
                float rgb[3];
                signal_at(p, min(x0 + i, p.width - 1), min(y0 + j, p.height - 1), rgb);
                sum += max(max(rgb[0], rgb[1]), rgb[2]);
            }
        mean = min(max(sum / 16.0f, 0.0f), 1.0f);
    }
    // One atomic a SIMD group, not one a thread.
    float mx = simd_max(mean), total = simd_sum(mean);
    if (simd_is_first()) {
        atomic_fetch_max_explicit(&a.out[0], as_type<uint>(mx), memory_order_relaxed);
        atomic_fetch_add_explicit((device atomic_float*)(a.out + 1), total, memory_order_relaxed);
    }
}
