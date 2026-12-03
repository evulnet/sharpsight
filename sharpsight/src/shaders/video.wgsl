// Draws the video into its rectangle: the enhanced picture, and with the before/after
// wipe, the original (bicubic-scaled, as an ordinary player shows it) left of the line.

struct View {
    // The video's rectangle on the surface, in pixels: x, y, width, height.
    rect: vec4<f32>,
    // x: the wipe line's position in pixels (or -1 with no wipe); y: its width; z: the
    // surface's steps (255, 1023) to dither deep pictures to, or 0 not to.
    wipe: vec4<f32>,
    // x: the enhanced picture is exactly the rectangle's size (draw it 1:1); y: a frame
    // counter, to vary the dither.
    flags: vec4<u32>,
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
    return clamp(r, vec4<f32>(0.0), vec4<f32>(1.0));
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

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let px = in.pos.xy;
    let local = px - view.rect.xy;
    if (any(local < vec2<f32>(0.0)) || any(local >= view.rect.zw)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let uv = local / view.rect.zw;
    if (view.wipe.x >= 0.0) {
        // White with a dark edge, so it shows on bright pictures and dark ones.
        let d = abs(px.x - view.wipe.x);
        if (d < view.wipe.y * 0.5) {
            return vec4<f32>(1.0, 1.0, 1.0, 1.0);
        }
        if (d < view.wipe.y * 0.5 + 1.0) {
            return vec4<f32>(0.0, 0.0, 0.0, 1.0);
        }
        if (px.x < view.wipe.x) {
            return vec4<f32>(bicubic(source, uv).rgb, 1.0);
        }
    }
    if (view.flags.x != 0u) {
        return vec4<f32>(dither(textureLoad(enhanced, vec2<i32>(local), 0).rgb, px), 1.0);
    }
    return vec4<f32>(dither(bicubic(enhanced, uv).rgb, px), 1.0);
}
