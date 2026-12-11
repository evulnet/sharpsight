//! `sharpsight flow-test`: the GPU's optical flow hardware (`sharpsight_cuda::oflow`) on
//! pictures whose motion is known, timed, and run over a training set's frame pairs to save
//! its flow (for scripts/interp-train, so the network learns from the motion it'll get).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use sharpsight_cuda::oflow::{self, Effort, FlowPlane, OpticalFlow};
use sharpsight_cuda::{Copy2d, Cuda, Event, Mem, Stream};

#[derive(clap::Args)]
pub struct FlowTest {
    /// Size of the generated pictures.
    #[arg(long, default_value = "1920x1080")]
    size: String,
    /// Flow grid, pixels (1, 2 or 4); the finest the GPU has if not given.
    #[arg(long)]
    grid: Option<u32>,
    /// How hard it searches: slow, medium or fast.
    #[arg(long, default_value = "slow")]
    effort: String,
    /// A picture (8-bit PNG) to move, instead of a generated texture.
    #[arg(long)]
    image: Option<PathBuf>,
    /// Time it at 720p, 1080p and 4K, each effort.
    #[arg(long)]
    time: bool,
    /// Save the flow of each pair of frames listed in this file ("from to" frame numbers a
    /// line, both ways wanted listed both ways) as .npy files.
    #[arg(long, requires_all = ["frames", "out"])]
    pairs: Option<PathBuf>,
    /// The frames, as NNNNN.png.
    #[arg(long)]
    frames: Option<PathBuf>,
    /// Make the frame at --t between these two PNGs on the GPU (flow both ways, then
    /// kernels/interp.cu, no network), saved as --png: to check against
    /// scripts/interp-train/interp.py.
    #[arg(long, num_args = 2, value_names = ["A", "B"], requires = "png")]
    interp: Option<Vec<PathBuf>>,
    #[arg(long, default_value_t = 0.5)]
    t: f32,
    #[arg(long)]
    png: Option<PathBuf>,
    /// Where to save: FROM_TO.npy (int16 [h, w, 2], S10.5 pixels) and FROM_TO_cost.npy.
    #[arg(long)]
    out: Option<PathBuf>,
}

fn parse_effort(s: &str) -> Result<Effort> {
    Ok(match s {
        "slow" => Effort::Slow,
        "medium" => Effort::Medium,
        "fast" => Effort::Fast,
        _ => bail!("effort is slow, medium or fast, not {s}"),
    })
}

fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once('x').context("a size is WIDTHxHEIGHT")?;
    Ok((w.parse()?, h.parse()?))
}

pub fn run(t: FlowTest) -> Result<()> {
    let cuda = Cuda::get()?;
    cuda.enter()?;
    let caps = oflow::caps(cuda)?;
    println!(
        "{}: optical flow {}.{}, grids {:?}, sizes {}x{} to {}x{}",
        cuda.name,
        caps.version.0,
        caps.version.1,
        caps.grids,
        caps.min_size.0,
        caps.min_size.1,
        caps.max_size.0,
        caps.max_size.1
    );
    let grid = match t.grid {
        Some(g) => g,
        None => caps.finest_grid().context("it lists no grid it can do")?,
    };
    let effort = parse_effort(&t.effort)?;
    let stream = Stream::new(cuda)?;
    if let Some(pairs) = &t.pairs {
        return dump(
            cuda,
            &stream,
            pairs,
            t.frames.as_deref().expect("required"),
            t.out.as_deref().expect("required"),
            grid,
            effort,
        );
    }
    if let Some(ab) = &t.interp {
        return interp_pair(cuda, &stream, &ab[0], &ab[1], t.t, t.png.as_deref().expect("required"), grid, effort);
    }
    let (w, h) = parse_size(&t.size)?;
    let texture = match &t.image {
        Some(p) => Grey::from_png(p)?,
        None => Grey::texture(w + 256, h + 256),
    };
    known_motion(cuda, &stream, &texture, w, h, grid, effort)?;
    if t.time {
        for (w, h) in [(1280, 720), (1920, 1080), (3840, 2160)] {
            if w > caps.max_size.0 || h > caps.max_size.1 {
                println!("{w}x{h}: bigger than it takes");
                continue;
            }
            for e in [Effort::Slow, Effort::Medium, Effort::Fast] {
                for g in caps.grids.iter().copied().filter(|g| [1, 2, 4].contains(g)) {
                    let ms = time(cuda, &stream, w, h, g, e)?;
                    println!("{w}x{h} {e:?} grid {g}: {ms:.2} ms a run (one way)");
                }
            }
        }
    }
    Ok(())
}

/// An 8-bit grey picture.
struct Grey {
    w: u32,
    h: u32,
    px: Vec<u8>,
}

impl Grey {
    /// A PNG's luma (BT.709 weights on its values as stored).
    fn from_png(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut r = png::Decoder::new(std::io::BufReader::new(file)).read_info()?;
        let mut buf = vec![0; r.output_buffer_size().context("too big")?];
        let info = r.next_frame(&mut buf)?;
        if info.bit_depth != png::BitDepth::Eight {
            bail!("{}: 8-bit PNGs only", path.display());
        }
        let n = match info.color_type {
            png::ColorType::Grayscale => 1,
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            png::ColorType::Indexed => bail!("{}: indexed PNGs aren't taken", path.display()),
        };
        let (w, h) = (info.width, info.height);
        let px = (0..(w * h) as usize)
            .map(|i| {
                let p = &buf[i * n..];
                if n < 3 {
                    p[0]
                } else {
                    (0.2126 * p[0] as f32 + 0.7152 * p[1] as f32 + 0.0722 * p[2] as f32).round() as u8
                }
            })
            .collect();
        Ok(Self { w, h, px })
    }

    /// Value noise at a few scales, with some hard edges: something to track everywhere.
    fn texture(w: u32, h: u32) -> Self {
        let hash = |x: i32, y: i32, s: u32| -> f32 {
            let mut n = (x as u32).wrapping_mul(0x27d4_eb2d)
                ^ (y as u32).wrapping_mul(0x1656_67b1)
                ^ s.wrapping_mul(0x9e37_79b9);
            n ^= n >> 15;
            n = n.wrapping_mul(0x85eb_ca6b);
            n ^= n >> 13;
            (n & 0xffff) as f32 / 65535.0
        };
        let noise = |x: f32, y: f32, cell: f32, s: u32| {
            let (fx, fy) = (x / cell, y / cell);
            let (ix, iy) = (fx.floor() as i32, fy.floor() as i32);
            let (ax, ay) = (fx - ix as f32, fy - iy as f32);
            let (sx, sy) = (ax * ax * (3.0 - 2.0 * ax), ay * ay * (3.0 - 2.0 * ay));
            let a = hash(ix, iy, s) + (hash(ix + 1, iy, s) - hash(ix, iy, s)) * sx;
            let b = hash(ix, iy + 1, s) + (hash(ix + 1, iy + 1, s) - hash(ix, iy + 1, s)) * sx;
            a + (b - a) * sy
        };
        let mut px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32, y as f32);
                let mut v = 0.35 * noise(fx, fy, 48.0, 1) + 0.3 * noise(fx, fy, 12.0, 2) + 0.2 * noise(fx, fy, 3.0, 3);
                // Blocks with hard edges.
                if noise(fx, fy, 96.0, 4) > 0.6 {
                    v += 0.25;
                }
                px.push((v.clamp(0.0, 1.0) * 255.0) as u8);
            }
        }
        Self { w, h, px }
    }

    /// Bilinear, edges held.
    fn at(&self, x: f32, y: f32) -> f32 {
        let x = x.clamp(0.0, (self.w - 1) as f32);
        let y = y.clamp(0.0, (self.h - 1) as f32);
        let (x0, y0) = (x.floor() as u32, y.floor() as u32);
        let (x1, y1) = ((x0 + 1).min(self.w - 1), (y0 + 1).min(self.h - 1));
        let (ax, ay) = (x - x0 as f32, y - y0 as f32);
        let p = |x: u32, y: u32| self.px[(y * self.w + x) as usize] as f32;
        let a = p(x0, y0) + (p(x1, y0) - p(x0, y0)) * ax;
        let b = p(x0, y1) + (p(x1, y1) - p(x0, y1)) * ax;
        a + (b - a) * ay
    }
}

/// Pixel of picture A to its place in B (None: hidden there, or not worth scoring).
type Motion = Box<dyn Fn(f32, f32) -> Option<(f32, f32)>>;
/// A picture's pixel to where in the texture it comes from.
type Source = Box<dyn Fn(f32, f32) -> (f32, f32)>;

/// A test: where each pixel of the first picture is in the second (None: hidden there, or
/// not worth scoring), and what the second picture shows at each pixel.
struct Case {
    name: &'static str,
    /// Pixel of picture A to its place in B.
    motion: Motion,
    a_from: Source,
    b_from: Source,
}

fn cases(w: u32, h: u32) -> Vec<Case> {
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let shift = |dx: f32, dy: f32| -> (Motion, Source) {
        (Box::new(move |_, _| Some((dx, dy))), Box::new(move |x, y| (x - dx, y - dy)))
    };
    let mut v = Vec::new();
    for (name, dx, dy) in [("shift 3.25, -1.5", 3.25, -1.5), ("shift 24, 10", 24.0, 10.0), ("shift 60, 0", 60.0, 0.0)] {
        let (motion, b_from) = shift(dx, dy);
        v.push(Case { name, motion, a_from: Box::new(|x, y| (x, y)), b_from });
    }
    // Zoom in 3% about the middle: a point at p goes to c + s (p - c).
    let s = 1.03;
    v.push(Case {
        name: "zoom 3%",
        a_from: Box::new(|x, y| (x, y)),
        motion: Box::new(move |x, y| Some(((s - 1.0) * (x - cx), (s - 1.0) * (y - cy)))),
        b_from: Box::new(move |x, y| (cx + (x - cx) / s, cy + (y - cy) / s)),
    });
    let a = 2f32.to_radians();
    let (sin, cos) = a.sin_cos();
    v.push(Case {
        name: "rotate 2 degrees",
        a_from: Box::new(|x, y| (x, y)),
        motion: Box::new(move |x, y| {
            let (px, py) = (x - cx, y - cy);
            Some((cos * px - sin * py - px, sin * px + cos * py - py))
        }),
        b_from: Box::new(move |x, y| {
            let (px, py) = (x - cx, y - cy);
            (cx + cos * px + sin * py, cy - sin * px + cos * py)
        }),
    });
    // A block moving 20 right over a background moving 4 left. The block's texture is the
    // texture far away (offset), so it differs from what's behind it.
    let (bx0, by0, bw, bh) = (w as f32 * 0.35, h as f32 * 0.3, w as f32 * 0.25, h as f32 * 0.35);
    let inside = move |x: f32, y: f32, ox: f32| x >= bx0 + ox && x < bx0 + bw + ox && y >= by0 && y < by0 + bh;
    v.push(Case {
        name: "block over background",
        a_from: Box::new(move |x, y| if inside(x, y, 0.0) { (x + 128.0, y + 128.0) } else { (x, y) }),
        motion: Box::new(move |x, y| {
            if inside(x, y, 0.0) {
                Some((20.0, 0.0))
            } else if inside(x - 4.0, y, 20.0) {
                // Background that the block covers in B.
                None
            } else {
                Some((-4.0, 0.0))
            }
        }),
        b_from: Box::new(move |x, y| if inside(x, y, 20.0) { (x - 20.0 + 128.0, y + 128.0) } else { (x + 4.0, y) }),
    });
    v
}

fn upload(stream: &Stream, dst: FlowPlane, px: &[u8], w: u32) -> Result<()> {
    let c = Copy2d {
        src: Mem::Host { ptr: px.as_ptr().cast(), pitch: w as usize },
        dst: Mem::Device { ptr: dst.ptr, pitch: dst.pitch },
        row_bytes: dst.width as usize,
        rows: dst.height as usize,
    };
    // SAFETY: both hold the rows; synced before `px` goes.
    unsafe { c.enqueue(stream)? };
    stream.sync()
}

/// The flow (x, y in pixels a grid cell) and the cost (a byte a cell, empty if not asked).
type Downloaded = (Vec<(f32, f32)>, Vec<u8>);

fn download(stream: &Stream, of: &OpticalFlow) -> Result<Downloaded> {
    let f = of.flow();
    let mut raw = vec![0u8; f.width as usize * 4 * f.height as usize];
    let c = Copy2d {
        src: Mem::Device { ptr: f.ptr, pitch: f.pitch },
        dst: Mem::Host { ptr: raw.as_mut_ptr().cast_const().cast(), pitch: f.width as usize * 4 },
        row_bytes: f.width as usize * 4,
        rows: f.height as usize,
    };
    // SAFETY: as above.
    unsafe { c.enqueue(stream)? };
    let mut cost = Vec::new();
    if let Some(cp) = of.cost() {
        cost = vec![0u8; (cp.width * cp.height) as usize];
        let c = Copy2d {
            src: Mem::Device { ptr: cp.ptr, pitch: cp.pitch },
            dst: Mem::Host { ptr: cost.as_mut_ptr().cast_const().cast(), pitch: cp.width as usize },
            row_bytes: cp.width as usize,
            rows: cp.height as usize,
        };
        // SAFETY: as above.
        unsafe { c.enqueue(stream)? };
    }
    stream.sync()?;
    let v = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| (i16::from_le_bytes([c[0], c[1]]) as f32 / 32.0, i16::from_le_bytes([c[2], c[3]]) as f32 / 32.0))
        .collect();
    Ok((v, cost))
}

fn known_motion(
    cuda: &'static Cuda,
    stream: &Stream,
    tex: &Grey,
    w: u32,
    h: u32,
    grid: u32,
    effort: Effort,
) -> Result<()> {
    if tex.w < w || tex.h < h {
        bail!("the picture's {}x{}, smaller than {w}x{h}", tex.w, tex.h);
    }
    let mut of = OpticalFlow::new(cuda, stream, w, h, grid, effort, true)?;
    // The texture's middle, so moved pictures have texture at their edges too.
    let (ox, oy) = ((tex.w - w) as f32 / 2.0, (tex.h - h) as f32 / 2.0);
    println!(
        "known motion, {w}x{h}, grid {grid}, {effort:?}: end-point error (pixels), share over 1 and 3 px, mean cost"
    );
    for case in cases(w, h) {
        let make = |from: &dyn Fn(f32, f32) -> (f32, f32)| -> Vec<u8> {
            (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let (sx, sy) = from(x as f32, y as f32);
                    tex.at(sx + ox, sy + oy) as u8
                })
                .collect()
        };
        let (a, b) = (make(&*case.a_from), make(&*case.b_from));
        upload(stream, of.input(0), &a, w)?;
        upload(stream, of.input(1), &b, w)?;
        of.run(0, 1, false)?;
        let (flow, cost) = download(stream, &of)?;
        let gw = w.div_ceil(grid);
        // Away from the edges, where what comes in from outside can't be known.
        let margin = 72.0;
        let (mut sum, mut n, mut over1, mut over3, mut cost_sum) = (0.0f64, 0u32, 0u32, 0u32, 0u64);
        for (i, &(fx, fy)) in flow.iter().enumerate() {
            let (gx, gy) = (i as u32 % gw, i as u32 / gw);
            let (x, y) = ((gx * grid) as f32 + grid as f32 / 2.0 - 0.5, (gy * grid) as f32 + grid as f32 / 2.0 - 0.5);
            if x < margin || y < margin || x > w as f32 - margin || y > h as f32 - margin {
                continue;
            }
            let Some((tx, ty)) = (case.motion)(x, y) else { continue };
            let e = ((fx - tx).powi(2) + (fy - ty).powi(2)).sqrt();
            sum += e as f64;
            n += 1;
            over1 += (e > 1.0) as u32;
            over3 += (e > 3.0) as u32;
            cost_sum += cost.get(i).copied().unwrap_or(0) as u64;
        }
        let n = n.max(1);
        println!(
            "  {:<22} {:6.3}  {:5.1}%  {:5.1}%  {:5.1}",
            case.name,
            sum / n as f64,
            over1 as f64 * 100.0 / n as f64,
            over3 as f64 * 100.0 / n as f64,
            cost_sum as f64 / n as f64
        );
    }
    Ok(())
}

fn time(cuda: &'static Cuda, stream: &Stream, w: u32, h: u32, grid: u32, effort: Effort) -> Result<f32> {
    let mut of = OpticalFlow::new(cuda, stream, w, h, grid, effort, true)?;
    let tex = Grey::texture(w + 16, h + 16);
    let pic = |d: usize| -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| tex.px[(y + 8) as usize * tex.w as usize + x as usize + d])
            .collect()
    };
    upload(stream, of.input(0), &pic(4), w)?;
    upload(stream, of.input(1), &pic(9), w)?;
    // Warm up, then time.
    for _ in 0..3 {
        of.run(0, 1, true)?;
    }
    let (start, end) = (Event::new(cuda)?, Event::new(cuda)?);
    let n = 30;
    start.record(stream)?;
    for _ in 0..n {
        of.run(0, 1, true)?;
    }
    end.record(stream)?;
    stream.sync()?;
    Ok(end.since(&start).unwrap_or(0.0) / n as f32)
}

fn npy(path: &Path, dtype: &str, shape: &[usize], data: &[u8]) -> Result<()> {
    let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
    let mut header = format!(
        "{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}{}), }}",
        if shape.len() == 1 { "," } else { "" }
    );
    // Padded so the data starts at a multiple of 64, ending in a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    let tmp = path.with_extension("npy.part");
    std::fs::write(&tmp, out)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn dump(
    cuda: &'static Cuda,
    stream: &Stream,
    pairs: &Path,
    frames: &Path,
    out: &Path,
    grid: u32,
    effort: Effort,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let list: Vec<(u32, u32)> = std::fs::read_to_string(pairs)?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut it = l.split_whitespace().map(str::parse::<u32>);
            match (it.next(), it.next()) {
                (Some(Ok(a)), Some(Ok(b))) => Ok((a, b)),
                _ => bail!("a pair is two frame numbers: {l:?}"),
            }
        })
        .collect::<Result<_>>()?;
    let mut session: Option<(u32, u32, OpticalFlow)> = None;
    let (mut done, mut skipped) = (0, 0);
    let started = std::time::Instant::now();
    for (a, b) in list {
        let path = out.join(format!("{a:05}_{b:05}.npy"));
        if path.exists() {
            skipped += 1;
            continue;
        }
        let pa = Grey::from_png(&frames.join(format!("{a:05}.png")))?;
        let pb = Grey::from_png(&frames.join(format!("{b:05}.png")))?;
        if (pa.w, pa.h) != (pb.w, pb.h) {
            bail!("frames {a} and {b} differ in size");
        }
        if session.as_ref().is_none_or(|(w, h, _)| (*w, *h) != (pa.w, pa.h)) {
            session = Some((pa.w, pa.h, OpticalFlow::new(cuda, stream, pa.w, pa.h, grid, effort, true)?));
        }
        let of = &mut session.as_mut().expect("made").2;
        upload(stream, of.input(0), &pa.px, pa.w)?;
        upload(stream, of.input(1), &pb.px, pb.w)?;
        // Pairs are independent: no hints from the last.
        of.run(0, 1, false)?;
        let (flow, cost) = download(stream, of)?;
        let f = of.flow();
        let raw: Vec<u8> = flow
            .iter()
            .flat_map(|&(x, y)| [((x * 32.0) as i16).to_le_bytes(), ((y * 32.0) as i16).to_le_bytes()])
            .flatten()
            .collect();
        npy(&out.join(format!("{a:05}_{b:05}_cost.npy")), "|u1", &[f.height as usize, f.width as usize], &cost)?;
        npy(&path, "<i2", &[f.height as usize, f.width as usize, 2], &raw)?;
        done += 1;
        if done % 100 == 0 {
            println!("{done} pairs ({:.0} s)", started.elapsed().as_secs_f32());
        }
    }
    std::fs::write(out.join("flow.json"), format!("{{\"grid\": {grid}, \"effort\": \"{effort:?}\"}}\n"))?;
    println!("{done} pairs saved, {skipped} there already, grid {grid}, {effort:?}");
    Ok(())
}

/// An 8-bit RGBA PNG's pixels (RGB given opaque alpha).
fn rgba_png(path: &Path) -> Result<(u32, u32, Vec<u8>)> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut r = png::Decoder::new(std::io::BufReader::new(file)).read_info()?;
    let mut buf = vec![0; r.output_buffer_size().context("too big")?];
    let info = r.next_frame(&mut buf)?;
    let px = match (info.color_type, info.bit_depth) {
        (png::ColorType::Rgba, png::BitDepth::Eight) => buf[..info.buffer_size()].to_vec(),
        (png::ColorType::Rgb, png::BitDepth::Eight) => {
            buf[..info.buffer_size()].as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect()
        }
        _ => bail!("{}: 8-bit RGB or RGBA PNGs only", path.display()),
    };
    Ok((info.width, info.height, px))
}

#[allow(clippy::too_many_arguments)]
fn interp_pair(
    cuda: &'static Cuda,
    stream: &Stream,
    a: &Path,
    b: &Path,
    t: f32,
    out: &Path,
    grid: u32,
    effort: Effort,
) -> Result<()> {
    use sharpsight_cuda::DeviceBuffer;
    use sharpsight_cuda::interp::{FramePixel, FrameRef, Interpolator};
    let (w, h, pa) = rgba_png(a)?;
    let (wb, hb, pb) = rgba_png(b)?;
    if (w, h) != (wb, hb) {
        bail!("the two pictures differ in size");
    }
    let interp = Interpolator::get(cuda)?;
    let row = w as usize * 4;
    let frames = [
        DeviceBuffer::rows(cuda, row, h as usize)?,
        DeviceBuffer::rows(cuda, row, h as usize)?,
        DeviceBuffer::rows(cuda, row, h as usize)?,
    ];
    let frame = |i: usize| FrameRef {
        ptr: frames[i].0.ptr(),
        pitch: frames[i].1,
        width: w,
        height: h,
        pixel: FramePixel::Rgba8,
    };
    for (i, px) in [&pa, &pb].into_iter().enumerate() {
        let c = Copy2d {
            src: Mem::Host { ptr: px.as_ptr().cast(), pitch: row },
            dst: Mem::Device { ptr: frame(i).ptr, pitch: frame(i).pitch },
            row_bytes: row,
            rows: h as usize,
        };
        // SAFETY: both hold the rows; synced below, before `px` goes.
        unsafe { c.enqueue(stream)? };
    }
    // Flow both ways, on the frames' grey, each into a buffer of its own.
    let mut of = OpticalFlow::new(cuda, stream, w, h, grid, effort, true)?;
    // SAFETY: the frames and the inputs live past the syncs.
    unsafe {
        interp.grey(stream, frame(0), of.input(0))?;
        interp.grey(stream, frame(1), of.input(1))?;
    }
    let f = of.flow();
    let flows = [
        DeviceBuffer::rows(cuda, f.width as usize * 4, f.height as usize)?,
        DeviceBuffer::rows(cuda, f.width as usize * 4, f.height as usize)?,
    ];
    let flow = |i: usize| FlowPlane { ptr: flows[i].0.ptr(), pitch: flows[i].1, width: f.width, height: f.height };
    for (i, (from, to)) in [(0, 1), (1, 0)].into_iter().enumerate() {
        of.run(from, to, false)?;
        let c = Copy2d {
            src: Mem::Device { ptr: f.ptr, pitch: f.pitch },
            dst: Mem::Device { ptr: flow(i).ptr, pitch: flow(i).pitch },
            row_bytes: f.width as usize * 4,
            rows: f.height as usize,
        };
        // SAFETY: both on the GPU, ours, in stream order.
        unsafe { c.enqueue(stream)? };
    }
    let (start, end) = (Event::new(cuda)?, Event::new(cuda)?);
    start.record(stream)?;
    // SAFETY: all ours, synced before they go.
    unsafe { interp.blend(stream, frame(0), frame(1), frame(2), flow(0), flow(1), (w, h), t)? };
    end.record(stream)?;
    let mut px = vec![0u8; row * h as usize];
    let c = Copy2d {
        src: Mem::Device { ptr: frame(2).ptr, pitch: frame(2).pitch },
        dst: Mem::Host { ptr: px.as_mut_ptr().cast_const().cast(), pitch: row },
        row_bytes: row,
        rows: h as usize,
    };
    // SAFETY: as above.
    unsafe { c.enqueue(stream)? };
    stream.sync()?;
    println!("{w}x{h} at t = {t}: the blend took {:.2} ms", end.since(&start).unwrap_or(0.0));
    let file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&px)?;
    println!("saved {}", out.display());
    Ok(())
}
