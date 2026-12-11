// The networks that change the video's luma before it's converted (ss-cuda's deblur.cu
// and skin.cu, for Metal): denoising and motion deblur (the same network, trained for
// each, from the frame and the two before it at half size, each 2x2 of samples as four
// channels) and skin texture (one frame at its own size, applied where the colour is a
// skin tone). The layers are nnconv.metal's; these make their input from the decoded
// plane and put their output back on it, written as a new plane in the source's format.

struct Luma {
    device const uchar* y0;  // luma: two frames before, one before (kept, rows packed), this
    device const uchar* y1;
    device const uchar* y2;
    int pitch0, pitch1, pitch2;
    int width, height;  // the picture's size
    int w2, h2, pw;  // the grid's size, and its channel buffers' rows (nnconv.metal)
    int bytes, maxcode, shift, full;  // (1 << bits) - 1; bits under the samples; full range
    float strength;
    int unshuffle, frames;  // samples a side a grid sample; frames seen (3, or 1)
    int out_ch;  // the last layer's channels
    float scale;  // the network's output times this is the change, 0 to 1 as limited range
    // Skin texture's gate, from chroma (null: everywhere).
    device const uchar* u;
    device const uchar* v;
    int pitch_c, sx, sy, interleaved;
    device half* in;  // the first layer's 16 channels
    device const float* d;  // the last layer's `out_ch`
    device uchar* out;  // the new luma plane
    int pitch_out;
    device uchar* keep;  // where this frame's luma's kept for the frames after (or null)
};

inline int luma_sample(device const uchar* base, int pitch, int x, int y, int bytes) {
    device const uchar* row = base + long(y) * pitch;
    return bytes == 1 ? int(row[x]) : int(((device const ushort*)row)[x]);
}

// 0 to 1, as limited range 8-bit video's code / 255 (as the networks were trained on).
inline float luma_value(constant Luma& s, device const uchar* p, int pitch, int x, int y) {
    float v = float(luma_sample(p, pitch, x, y, s.bytes) >> s.shift) / s.maxcode;
    return s.full ? (16.f + v * 219.f) / 255.f : v;
}

inline float luma_band(float v, float lo, float hi, float m) {
    float a = saturate((v - lo + m) / (2.f * m)), b = saturate((v - hi + m) / (2.f * m));
    return a * a * (3.f - 2.f * a) * (1.f - b * b * (3.f - 2.f * b));
}

// How much a pixel's colour is a skin tone, 0 to 1 (skin.cu's gate).
inline float luma_gate(constant Luma& s, int x, int y) {
    int cx = x >> s.sx, cy = y >> s.sy;
    int cb, cr;
    if (s.interleaved) {
        cb = luma_sample(s.u, s.pitch_c, 2 * cx, cy, s.bytes);
        cr = luma_sample(s.u, s.pitch_c, 2 * cx + 1, cy, s.bytes);
    } else {
        cb = luma_sample(s.u, s.pitch_c, cx, cy, s.bytes);
        cr = luma_sample(s.v, s.pitch_c, cx, cy, s.bytes);
    }
    float k = 256.f / (s.maxcode + 1);
    float u = (cb >> s.shift) * k, v = (cr >> s.shift) * k, l = luma_value(s, s.y2, s.pitch2, x, y) * 255.f;
    if (s.full) {
        u = 128.f + (u - 128.f) * (224.f / 255.f);
        v = 128.f + (v - 128.f) * (224.f / 255.f);
    }
    return luma_band(u, 77.f, 127.f, 4.f) * luma_band(v, 133.f, 173.f, 4.f) * luma_band(l, 40.f, 1000.f, 4.f);
}

// This frame's luma, kept (rows packed) for the frames after.
kernel void luma_keep(constant Luma& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= s.width || y >= s.height) return;
    device const uchar* src = s.y2 + long(y) * s.pitch2;
    device uchar* dst = s.keep + long(y) * s.width * s.bytes;
    if (s.bytes == 1)
        dst[x] = src[x];
    else
        ((device ushort*)dst)[x] = ((device const ushort*)src)[x];
}

// The input channels: frame f's samples in a grid sample (dy * unshuffle + dx) as channel
// f * unshuffle^2 + dy * unshuffle + dx, less a half; the rest zero.
kernel void luma_pack(constant Luma& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= s.w2 || y >= s.h2) return;
    half c[16];
    for (int k = 0; k < 16; k++) c[k] = 0.0h;
    device const uchar* p[3] = {s.y0, s.y1, s.y2};
    int pitch[3] = {s.pitch0, s.pitch1, s.pitch2};
    int u = s.unshuffle, n = u * u;
    for (int f = 3 - s.frames; f < 3; f++)
        for (int k = 0; k < n; k++) {
            int xx = min(u * x + k % u, s.width - 1);
            int yy = min(u * y + k / u, s.height - 1);
            c[(f - 3 + s.frames) * n + k] = half(luma_value(s, p[f], pitch[f], xx, yy) - 0.5f);
        }
    device half* o = s.in + (long(y + NN_PAD) * s.pw + x + NN_PAD) * 16;
    for (int k = 0; k < 16; k++) o[k] = c[k];
}

// The network's change on the luma: PyTorch's pixel_shuffle, channel dy * side + dx of the
// grid sample, times `scale` (and the gate, for skin), in this video's range.
kernel void luma_out(constant Luma& s [[buffer(0)]], uint2 gid [[thread_position_in_grid]]) {
    int x = gid.x, y = gid.y;
    if (x >= s.width || y >= s.height) return;
    int raw = luma_sample(s.y2, s.pitch2, x, y, s.bytes);
    float g = s.u ? luma_gate(s, x, y) : 1.f;
    if (g > 0.f) {
        int u = s.unshuffle;
        float d = s.d[(long(y / u + NN_PAD) * s.pw + x / u + NN_PAD) * s.out_ch + (y % u) * u + x % u];
        d *= s.scale * g * s.strength * (s.full ? 255.f / 219.f : 1.f);
        float v = saturate(float(raw >> s.shift) / s.maxcode + d);
        raw = int(rint(v * s.maxcode)) << s.shift;
    }
    device uchar* row = s.out + long(y) * s.pitch_out;
    if (s.bytes == 1)
        row[x] = uchar(raw);
    else
        ((device ushort*)row)[x] = ushort(raw);
}
