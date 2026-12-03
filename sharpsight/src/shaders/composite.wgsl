// Puts the overlay (the controls and subtitles, drawn in SDR: sRGB values, premultiplied)
// over HDR video in scRGB, with SDR white at `k.x` (SDR white nits / 80).

@group(0) @binding(0) var<uniform> k: vec4<f32>;
@group(0) @binding(1) var overlay: texture_2d<f32>;

struct Out {
    @builtin(position) pos: vec4<f32>,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Out {
    let p = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    var o: Out;
    o.pos = vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    let c = textureLoad(overlay, vec2<i32>(in.pos.xy), 0);
    if (c.a <= 0.0) {
        discard;
    }
    let rgb = to_linear(clamp(c.rgb / c.a, vec3<f32>(0.0), vec3<f32>(1.0))) * k.x;
    return vec4<f32>(rgb * c.a, c.a);
}
