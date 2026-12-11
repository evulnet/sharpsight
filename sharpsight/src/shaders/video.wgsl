// Draws the video into its rectangle: the enhanced picture, and with the before/after
// wipe, the original (scaled the same way, but without VSR) left of the line.

struct View {
    // The video's rectangle on the surface, in pixels: x, y, width, height.
    rect: vec4<f32>,
    // x: the wipe line's position in pixels (or -1 with no wipe); y: its width; z: the
    // surface's steps (255, 1023) to dither deep pictures to, or 0 not to; w: sharpening,
    // 0 (none) to 1.
    wipe: vec4<f32>,
    // x: the enhanced picture, cropped, is exactly the rectangle's size (draw it 1:1, from
    // z, w: where the crop starts in it); y: a frame counter, to vary the dither.
    flags: vec4<u32>,
    // Drawing HDR (scRGB): x, how the pictures are encoded (0 as the surface wants, 1 gamma
    // 2.4, 2 sRGB, 3 PQ BT.2020); y, what decoded 1.0 is in scRGB; z, 1 in HDR (values over
    // 1 are kept); w, SDR white in scRGB (for the wipe line).
    decode: vec4<f32>,
    // The original's x and y, when comparing (RTX HDR's picture is PQ, the original SDR).
    source_decode: vec4<f32>,
    // The part of the picture in the rectangle (cropped): left, top, width, height, as
    // fractions of it.
    crop: vec4<f32>,
    // x: quarter turns clockwise to show it upright (the crop is the picture's way up);
    // y: a number for each of the video's frames, for the grain; z: the grain's strength,
    // 0 to 1 (a float's bits).
    turn: vec4<u32>,
}

@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var enhanced: texture_2d<f32>;
@group(0) @binding(2) var source: texture_2d<f32>;
@group(0) @binding(3) var linear: sampler;

struct Out {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    // One triangle covering the surface.
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Out;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

// Catmull-Rom from nine bilinear taps (the usual trick: weights folded into offsets).
fn bicubic(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(t));
    let p = uv * size;
    let c = floor(p - 0.5) + 0.5;
    let f = p - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let o12 = w2 / w12;
    let t0 = (c - 1.0) / size;
    let t3 = (c + 2.0) / size;
    let t12 = (c + o12) / size;
    var r = vec4<f32>(0.0);
    r += textureSampleLevel(t, linear, vec2<f32>(t0.x, t0.y), 0.0) * w0.x * w0.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t12.x, t0.y), 0.0) * w12.x * w0.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t3.x, t0.y), 0.0) * w3.x * w0.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t0.x, t12.y), 0.0) * w0.x * w12.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t12.x, t12.y), 0.0) * w12.x * w12.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t3.x, t12.y), 0.0) * w3.x * w12.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t0.x, t3.y), 0.0) * w0.x * w3.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t12.x, t3.y), 0.0) * w12.x * w3.y;
    r += textureSampleLevel(t, linear, vec2<f32>(t3.x, t3.y), 0.0) * w3.x * w3.y;
    return r;
}

// Catmull-Rom's kernel.
fn cr(x: f32) -> f32 {
    let a = abs(x);
    if (a < 1.0) {
        return (1.5 * a - 2.5) * a * a + 1.0;
    }
    if (a < 2.0) {
        return ((-0.5 * a + 2.5) * a - 4.0) * a + 2.0;
    }
    return 0.0;
}

// The most a picture is shrunk with the full kernel; beyond, it's the kernel for this (a
// window far smaller than the picture is rare, and 4x already takes 16 x 16 taps).
const MOST_SHRINK: f32 = 4.0;

// A picture's values to linear light and back, for shrinking (`mode`: x of `decode`, 0 is
// linear already in HDR and gamma on an SDR surface). Signed, so scRGB's negatives survive.
fn to_light(c: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 0u && view.decode.z != 0.0) {
        return c;
    }
    if (mode == 3u) {
        return pq_eotf(c);
    }
    return sign(c) * pow(abs(c), vec3<f32>(2.4));
}

fn from_light(c: vec3<f32>, mode: u32) -> vec3<f32> {
    if (mode == 0u && view.decode.z != 0.0) {
        return c;
    }
    if (mode == 3u) {
        return pq_oetf(c);
    }
    return sign(c) * pow(abs(c), vec3<f32>(1.0 / 2.4));
}

// Shrinking by `r` texels a screen pixel: Catmull-Rom widened r times, so detail finer than
// a screen pixel is averaged away rather than aliasing (moire on fine patterns, crawling
// edges) as point or bilinear taps would. Weights are normalised, so edges are kept.
//
// In linear light, what the screen's light adds up to: averaged as stored, a thin bright
// line or a star shrunk 3x kept a quarter of its brightness, and red/green detail went dark.
// Each colour's kept within the range of the texels the pixel covers, so the lobes can't
// ring past them (in linear light they would, as dark halos). Against what a camera with
// that many pixels would see, 1.5 to 2.6 dB closer than before (scripts/downscale-check).
fn downscaled(t: texture_2d<f32>, uv: vec2<f32>, ratio: vec2<f32>, mode: u32) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(t));
    let r = clamp(ratio, vec2<f32>(1.0), vec2<f32>(MOST_SHRINK));
    let p = uv * size - 0.5;
    let base = vec2<i32>(floor(p));
    let reach = vec2<i32>(ceil(2.0 * r));
    let last = vec2<i32>(size) - 1;
    // The texels it covers: at least the nearest.
    let cover = max(0.5 * ratio, vec2<f32>(0.5)) + 1e-3;
    var sum = vec3<f32>(0.0);
    var total = 0.0;
    var lo = vec3<f32>(1e30);
    var hi = vec3<f32>(-1e30);
    for (var j = 1 - reach.y; j <= reach.y; j++) {
        let dy = f32(base.y + j) - p.y;
        let wy = cr(dy / r.y);
        if (wy == 0.0) {
            continue;
        }
        let y = clamp(base.y + j, 0, last.y);
        for (var i = 1 - reach.x; i <= reach.x; i++) {
            let dx = f32(base.x + i) - p.x;
            let w = cr(dx / r.x) * wy;
            let v = to_light(textureLoad(t, vec2<i32>(clamp(base.x + i, 0, last.x), y), 0).rgb, mode);
            sum += v * w;
            total += w;
            if (abs(dx) <= cover.x && abs(dy) <= cover.y) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
    }
    return vec4<f32>(from_light(clamp(sum / total, lo, hi), mode), 1.0);
}

// The texels of `t` (the part of it cropped) to a screen pixel, across and down.
fn shrink(t: texture_2d<f32>) -> vec2<f32> {
    var shown = view.rect.zw;
    if ((view.turn.x & 1u) == 1u) {
        shown = view.rect.wz;
    }
    return vec2<f32>(textureDimensions(t)) * view.crop.zw / shown;
}

// `t` at `uv`, shown at the rectangle's size: bicubic when it's enlarged, widened when it's
// shrunk.
// `mode`: x of the picture's `decode`.
fn scaled(t: texture_2d<f32>, uv: vec2<f32>, mode: u32) -> vec4<f32> {
    let r = shrink(t);
    if (any(r > vec2<f32>(1.01))) {
        return downscaled(t, uv, r, mode);
    }
    return bicubic(t, uv);
}

fn pq_eotf(e: vec3<f32>) -> vec3<f32> {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let p = pow(max(e, vec3<f32>(0.0)), vec3<f32>(1.0 / m2));
    return pow(max(p - c1, vec3<f32>(0.0)) / (c2 - c3 * p), vec3<f32>(1.0 / m1));
}

fn pq_oetf(y: vec3<f32>) -> vec3<f32> {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let p = pow(max(y, vec3<f32>(0.0)), vec3<f32>(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3<f32>(m2));
}

// Contrast-adaptive sharpening: the pixel pushed away from its four neighbours, by less
// where they already span a lot (strong edges, which would ring) or near black or white.
// As src/shot.rs does it for screenshots.
fn cas(c: vec3<f32>, n: vec3<f32>, s: vec3<f32>, e: vec3<f32>, w: vec3<f32>, amount: f32) -> vec3<f32> {
    let lo = min(c, min(min(n, s), min(e, w)));
    let hi = max(c, max(max(n, s), max(e, w)));
    let room = min(lo, vec3<f32>(1.0) - min(hi, vec3<f32>(1.0)));
    let amp = sqrt(clamp(room / max(hi, vec3<f32>(1.0 / 1024.0)), vec3<f32>(0.0), vec3<f32>(1.0)));
    let k = -amp / mix(8.0, 5.0, amount);
    return max((c + (n + s + e + w) * k) / (1.0 + 4.0 * k), vec3<f32>(0.0));
}

fn texel(t: texture_2d<f32>, p: vec2<i32>) -> vec3<f32> {
    return textureLoad(t, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(t)) - 1), 0).rgb;
}

// The enhanced picture at `uv` (or texel `p` drawn 1:1), sharpened as asked.
fn enhanced_at(uv: vec2<f32>, p: vec2<i32>, one: bool) -> vec3<f32> {
    let amount = view.wipe.w;
    if (one) {
        let c = texel(enhanced, p);
        if (amount <= 0.0) {
            return c;
        }
        return cas(c, texel(enhanced, p - vec2<i32>(0, 1)), texel(enhanced, p + vec2<i32>(0, 1)),
                   texel(enhanced, p + vec2<i32>(1, 0)), texel(enhanced, p - vec2<i32>(1, 0)), amount);
    }
    let c = scaled(enhanced, uv, u32(view.decode.x)).rgb;
    if (amount <= 0.0) {
        return c;
    }
    // Neighbours a screen pixel away (bilinear is enough for them).
    var d = view.crop.zw / view.rect.zw;
    if ((view.turn.x & 1u) == 1u) {
        d = view.crop.zw / view.rect.wz;
    }
    return cas(c,
        textureSampleLevel(enhanced, linear, uv - vec2<f32>(0.0, d.y), 0.0).rgb,
        textureSampleLevel(enhanced, linear, uv + vec2<f32>(0.0, d.y), 0.0).rgb,
        textureSampleLevel(enhanced, linear, uv + vec2<f32>(d.x, 0.0), 0.0).rgb,
        textureSampleLevel(enhanced, linear, uv - vec2<f32>(d.x, 0.0), 0.0).rgb,
        amount);
}

// A picture's values as the surface takes them.
// `d`: x and y of `decode`.
fn shown(raw: vec3<f32>, d: vec2<f32>) -> vec3<f32> {
    let mode = u32(d.x);
    if (mode == 0u) {
        if (view.decode.z == 0.0) {
            return clamp(raw, vec3<f32>(0.0), vec3<f32>(1.0));
        }
        return raw;
    }
    let c = clamp(raw, vec3<f32>(0.0), vec3<f32>(1.0));
    var lin: vec3<f32>;
    if (mode == 1u) {
        lin = pow(c, vec3<f32>(2.4));
    } else if (mode == 2u) {
        lin = select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
    } else {
        // BT.2020 to BT.709 (negative where it's outside 709: scRGB keeps those).
        let m = mat3x3<f32>(
            vec3<f32>(1.6605, -0.1246, -0.0182),
            vec3<f32>(-0.5876, 1.1329, -0.1006),
            vec3<f32>(-0.0728, -0.0083, 1.1187),
        );
        lin = m * pq_eotf(c);
    }
    return lin * d.y;
}

// A hash to dither with: different every pixel and every frame, 0 to 1.
fn noise(p: vec2<u32>, frame: u32, channel: u32) -> f32 {
    var h = p.x * 0x8da6b343u ^ p.y * 0xd8163841u ^ frame * 0xcb1ab31fu ^ channel * 0x165667b1u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    h *= 0x297a2d39u;
    h ^= h >> 15u;
    return f32(h & 0xffffffu) / 16777216.0;
}

// Smooth noise on a grid `cell` pixels apart, -1 to 1.
fn value_noise(px: vec2<f32>, cell: f32, seed: u32, channel: u32) -> f32 {
    let q = px / cell;
    let i = floor(q);
    let f = q - i;
    let u = f * f * (3.0 - 2.0 * f);
    let c = vec2<u32>(vec2<i32>(i) + vec2<i32>(4096));
    let a = noise(c, seed, channel);
    let b = noise(c + vec2<u32>(1u, 0u), seed, channel);
    let d = noise(c + vec2<u32>(0u, 1u), seed, channel);
    let e = noise(c + vec2<u32>(1u, 1u), seed, channel);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y) * 2.0 - 1.0;
}

// Film grain, added to the enhanced picture as it's shown (`c`, encoded; or linear, with
// `linear`). It hides what over-smooth video lacks (skin, fabric, foliage that VSR or the
// encoder made waxy) the way film does. Grain about one and a half screen pixels across,
// the same in all three channels, new every video frame (frames generated in between get
// theirs too), strongest in the mid-tones, as film's is.
fn grain(c: vec3<f32>, px: vec2<f32>, linear: bool) -> vec3<f32> {
    let amount = bitcast<f32>(view.turn.z);
    if (amount <= 0.0) {
        return c;
    }
    let seed = view.turn.y;
    let g = 0.55 * (noise(vec2<u32>(px), seed, 9u) * 2.0 - 1.0)
          + 0.45 * value_noise(px, 2.0, seed, 10u)
          + 0.35 * value_noise(px, 3.0, seed, 11u);
    var e = c;
    if (linear) {
        e = pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4));
    }
    let l = dot(min(e, vec3<f32>(1.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    let shape = 0.3 + 2.8 * l * (1.0 - l);
    e = max(e + vec3<f32>(g * shape * amount * 0.07), vec3<f32>(0.0));
    if (linear) {
        return pow(e, vec3<f32>(2.4));
    }
    return e;
}

// Triangular dither of one step, so gradients finer than the surface's steps don't band.
fn dither(c: vec3<f32>, px: vec2<f32>) -> vec3<f32> {
    let steps = view.wipe.z;
    if (steps <= 0.0) {
        return c;
    }
    let p = vec2<u32>(px);
    let f = view.flags.y;
    let d = vec3<f32>(
        noise(p, f, 0u) + noise(p, f, 3u) - 1.0,
        noise(p, f, 1u) + noise(p, f, 4u) - 1.0,
        noise(p, f, 2u) + noise(p, f, 5u) - 1.0,
    );
    return clamp(round(c * steps + d) / steps, vec3<f32>(0.0), vec3<f32>(1.0));
}

// The first of two passes when the enhanced picture's shrunk and sharpened: it shrunk to
// the size it's shown (its own way up, cropped), into a picture the second pass sharpens
// 1:1 (see render.rs).
@fragment
fn fs_shrink(in: Out) -> @location(0) vec4<f32> {
    var shown = view.rect.zw;
    if ((view.turn.x & 1u) == 1u) {
        shown = view.rect.wz;
    }
    let uv = view.crop.xy + in.pos.xy / shown * view.crop.zw;
    return scaled(enhanced, uv, u32(view.decode.x));
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let px = in.pos.xy;
    let local = px - view.rect.xy;
    if (any(local < vec2<f32>(0.0)) || any(local >= view.rect.zw)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // Where in the picture, its own way up, this point of the turned rectangle is.
    let n = local / view.rect.zw;
    var s = n;
    let last = vec2<i32>(view.rect.zw) - 1;
    let li = vec2<i32>(local);
    var pi = li;
    switch view.turn.x {
        case 1u: { s = vec2<f32>(n.y, 1.0 - n.x); pi = vec2<i32>(li.y, last.x - li.x); }
        case 2u: { s = vec2<f32>(1.0 - n.x, 1.0 - n.y); pi = last - li; }
        case 3u: { s = vec2<f32>(1.0 - n.y, n.x); pi = vec2<i32>(last.y - li.y, li.x); }
        default: {}
    }
    let uv = view.crop.xy + s * view.crop.zw;
    if (view.wipe.x >= 0.0) {
        // White with a dark edge, so it shows on bright pictures and dark ones.
        let d = abs(px.x - view.wipe.x);
        if (d < view.wipe.y * 0.5) {
            return vec4<f32>(vec3<f32>(view.decode.w), 1.0);
        }
        if (d < view.wipe.y * 0.5 + 1.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        if (px.x < view.wipe.x) {
            return vec4<f32>(shown(scaled(source, uv, u32(view.source_decode.x)).rgb, view.source_decode.xy), 1.0);
        }
    }
    let p = pi + vec2<i32>(view.flags.zw);
    // scRGB pictures are linear already; the rest are encoded.
    let linear = view.decode.x == 0.0 && view.decode.z != 0.0;
    let c = grain(enhanced_at(uv, p, view.flags.x != 0u), px, linear);
    return vec4<f32>(dither(shown(c, view.decode.xy), px), 1.0);
}
