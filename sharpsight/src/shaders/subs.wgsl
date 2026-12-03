// Draws subtitle bitmaps (premultiplied RGBA, packed into one atlas) over the video, one
// quad each, pixel for pixel: they were drawn at the display's resolution.

struct Screen {
    // x, y: the surface's size in pixels.
    size: vec4<f32>,
}

@group(0) @binding(0) var<uniform> screen: Screen;
@group(0) @binding(1) var atlas: texture_2d<f32>;

struct Piece {
    // Where it goes on the surface: x, y, width, height in pixels.
    @location(0) dst: vec4<f32>,
    // Its top-left corner in the atlas.
    @location(1) src: vec2<f32>,
}

struct Out {
    @builtin(position) pos: vec4<f32>,
    // Atlas pixel = surface pixel + this.
    @location(0) @interpolate(flat) offset: vec2<f32>,
}

@vertex
fn vs(@builtin(vertex_index) i: u32, piece: Piece) -> Out {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let p = piece.dst.xy + corners[i] * piece.dst.zw;
    var o: Out;
    o.pos = vec4<f32>(p.x / screen.size.x * 2.0 - 1.0, 1.0 - p.y / screen.size.y * 2.0, 0.0, 1.0);
    o.offset = piece.src - piece.dst.xy;
    return o;
}

@fragment
fn fs(in: Out) -> @location(0) vec4<f32> {
    return textureLoad(atlas, vec2<i32>(floor(in.pos.xy + in.offset)), 0);
}
