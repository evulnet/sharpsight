// Sharpsight's own 2x upscaler (ss-cuda's upscale.cu, for Metal): the frame's luma and the
// two before it through a trained network (the layers: nnconv.metal) whose output is the
// detail a bicubic upscale misses. Here without the blend into VSR's upscale. The grid's
// samples are `unshuffle` x `unshuffle` of the video's (2 for the usual network, 1 for
// the costlier one at the video's own size), each giving `2 * unshuffle` square of the
// picture twice the size, from the last layer's `out_ch` channels.

struct Upscale {
    device const uchar* src;  // the picture, packed RGB
    int src_pitch, width, height, format;  // format: 0 RGBA, 1 10-bit
    device const half* y0;  // luma (`width` a row): two frames before, one before, this
    device const half* y1;
    device half* y2;
    int w2, h2, pw;  // the grid's size, and its channel buffers' rows (nnconv.metal)
    float strength;
    int unshuffle, out_ch;
    device half* in;  // the first layer's 16 channels
    device const float* d;  // the last layer's `out_ch`
    device uchar* out;  // twice the size, packed as `src`
    int out_pitch;
};

inline float3 up_load(device const uchar* base, int pitch, int x, int y, int format) {
    device const uchar* row = base + long(y) * pitch;
    if (format == 0) {
        uchar4 c = ((device const uchar4*)row)[x];
        return float3(c.xyz) / 255.0f;
    }
    uint v = ((device const uint*)row)[x];
    return float3(v & 1023u, (v >> 10) & 1023u, (v >> 20) & 1023u) / 1023.0f;
}

inline void up_store(device uchar* base, int pitch, int x, int y, int format, float3 c) {
    c = saturate(c);
    device uchar* row = base + long(y) * pitch;
    if (format == 0) {
        ((device uchar4*)row)[x] = uchar4(uchar3(c * 255.0f + 0.5f), 255);
        return;
    }
    uint3 q = uint3(c * 1023.0f + 0.5f);
    ((device uint*)row)[x] = (3u << 30) | q.x | (q.y << 10) | (q.z << 20);
}

// This frame's luma as the network was trained on it: limited range 8-bit video's code /
// 255, from BT.709's weights of the (gamma-encoded) colours.
kernel void upscale_luma(constant Upscale& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= s.width || y >= s.height) return;
    float3 c = up_load(s.src, s.src_pitch, x, y, s.format);
    float v = (16.f + 219.f * dot(c, float3(0.2126f, 0.7152f, 0.0722f))) / 255.f;
    s.y2[long(y) * s.width + x] = half(v);
}

// The input channels: frame f's samples in a grid sample (dy * unshuffle + dx) as channel
// f * unshuffle^2 + dy * unshuffle + dx, less a half; the rest zero.
kernel void upscale_pack(constant Upscale& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= s.w2 || y >= s.h2) return;
    half c[16];
    for (int k = 0; k < 16; k++) c[k] = 0.0h;
    device const half* p[3] = {s.y0, s.y1, s.y2};
    int u = s.unshuffle, n = u * u;
    for (int f = 0; f < 3; f++)
        for (int k = 0; k < n; k++) {
            int xx = min(u * x + k % u, s.width - 1);
            int yy = min(u * y + k / u, s.height - 1);
            c[f * n + k] = half(float(p[f][long(yy) * s.width + xx]) - 0.5f);
        }
    device half* o = s.in + (long(y + NN_PAD) * s.pw + x + NN_PAD) * 16;
    for (int k = 0; k < 16; k++) o[k] = c[k];
}

// PyTorch's bicubic weights (a = -0.75): for samples up to one away, and one to two.
constant float CUBIC_A = -0.75f;
inline float cubic_near(float x) { return ((CUBIC_A + 2.f) * x - (CUBIC_A + 3.f)) * x * x + 1.f; }
inline float cubic_far(float x) { return ((CUBIC_A * x - 5.f * CUBIC_A) * x + 8.f * CUBIC_A) * x - 4.f * CUBIC_A; }

// One thread a sample of the picture twice the size: the colours upscaled bicubically, plus
// the network's luma change times each colour's slope against luma there (upscale.cu).
kernel void upscale_out(constant Upscale& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= 2 * s.width || y >= 2 * s.height) return;
    float sx = (x + 0.5f) * 0.5f - 0.5f, sy = (y + 0.5f) * 0.5f - 0.5f;
    int ix = int(floor(sx)), iy = int(floor(sy));
    float tx = sx - ix, ty0 = sy - iy;
    float wx[4] = {cubic_far(tx + 1.f), cubic_near(tx), cubic_near(1.f - tx), cubic_far(2.f - tx)};
    float wy[4] = {cubic_far(ty0 + 1.f), cubic_near(ty0), cubic_near(1.f - ty0), cubic_far(2.f - ty0)};
    float3 c = 0.0f;
    float sw = 0.f, sl = 0.f, sll = 0.f;
    float3 sc = 0.0f, slc = 0.0f, scc = 0.0f;
    for (int j = 0; j < 4; j++) {
        int yy = clamp(iy - 1 + j, 0, s.height - 1);
        float ty = max(2.0f - abs(float(j - 1) - ty0), 0.0f);
        float3 r = 0.0f;
        for (int i = 0; i < 4; i++) {
            float3 p = up_load(s.src, s.src_pitch, clamp(ix - 1 + i, 0, s.width - 1), yy, s.format);
            r += wx[i] * p;
            float w = ty * max(2.0f - abs(float(i - 1) - tx), 0.0f);
            float l = dot(p, float3(0.2126f, 0.7152f, 0.0722f));
            sw += w;
            sl += w * l;
            sll += w * l * l;
            sc += w * p;
            slc += w * l * p;
            scc += w * p * p;
        }
        c += wy[j] * r;
    }
    int side = 2 * s.unshuffle;
    float d = s.d[(long(y / side + NN_PAD) * s.pw + x / side + NN_PAD) * s.out_ch + (y % side) * side + x % side];
    d *= 0.125f * s.strength * (255.f / 219.f);
    float3 a = 1.0f;
    float iw = 1.0f / sw, ml = sl * iw, vl = max(sll * iw - ml * ml, 0.0f);
    if (vl > (1.5f / 255.f) * (1.5f / 255.f)) {
        float3 mc = sc * iw;
        float3 cov = slc * iw - ml * mc;
        float3 v3 = max(scc * iw - mc * mc, 0.0f);
        float vc = v3.x + v3.y + v3.z;
        float t = saturate(dot(cov, cov) / (vl * (vc + 1e-6f)));
        a = clamp(1.f + t * (cov / vl - 1.f), -1.f, 4.f);
        a += 1.f - dot(a, float3(0.2126f, 0.7152f, 0.0722f));
    }
    up_store(s.out, s.out_pitch, x, y, s.format, c + a * d);
}
