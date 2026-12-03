//! Screenshots: the picture as enhanced, the original, or both side by side, each at its
//! own resolution, saved as PNG. SDR pictures are 8-bit (or 16 if they're deeper); HDR ones
//! 16-bit PQ BT.2020, tagged so (cICP) for viewers that show HDR.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

use crate::engine::Encoding;
use crate::render::{Picture, half_to_f32};

/// What a screenshot's of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ShotKind {
    /// What's shown: VSR's (and RTX HDR's) output.
    #[default]
    Enhanced,
    /// The decoded picture, before enhancing.
    Original,
    /// The original (scaled to the same height) left, the enhanced right.
    SideBySide,
}

impl ShotKind {
    pub const ALL: [ShotKind; 3] = [ShotKind::Enhanced, ShotKind::Original, ShotKind::SideBySide];

    pub fn label(self) -> &'static str {
        match self {
            ShotKind::Enhanced => "Enhanced",
            ShotKind::Original => "Original",
            ShotKind::SideBySide => "Side by side",
        }
    }

    /// The original's wanted (so it has to be on the display).
    pub fn needs_original(self) -> bool {
        self != ShotKind::Enhanced
    }
}

/// A picture as RGB floats, in its own coding (0 to 1): PQ BT.2020, or SDR as it was.
struct Image {
    width: u32,
    height: u32,
    rgb: Vec<[f32; 3]>,
    pq: bool,
    /// More than 8 bits in it.
    deep: bool,
}

fn image(p: &Picture) -> Result<Image> {
    let n = (p.width * p.height) as usize;
    let mut rgb = Vec::with_capacity(n);
    let deep;
    match p.format {
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {
            deep = false;
            for c in p.pixels.as_chunks::<4>().0 {
                rgb.push([c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]);
            }
        }
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => {
            deep = false;
            for c in p.pixels.as_chunks::<4>().0 {
                rgb.push([c[2] as f32 / 255.0, c[1] as f32 / 255.0, c[0] as f32 / 255.0]);
            }
        }
        wgpu::TextureFormat::Rgb10a2Unorm => {
            deep = true;
            for c in p.pixels.as_chunks::<4>().0 {
                let v = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let f = |s: u32| ((v >> s) & 1023) as f32 / 1023.0;
                rgb.push([f(0), f(10), f(20)]);
            }
        }
        wgpu::TextureFormat::Rgba16Float => {
            deep = true;
            for c in p.pixels.as_chunks::<8>().0 {
                let f = |i: usize| half_to_f32(u16::from_le_bytes([c[i * 2], c[i * 2 + 1]]));
                rgb.push([f(0), f(1), f(2)]);
            }
        }
        f => bail!("can't save a {f:?} picture"),
    }
    let mut img = Image { width: p.width, height: p.height, rgb, pq: p.encoding == Encoding::Pq, deep };
    match p.encoding {
        // Linear BT.709, 1 being 80 nits: as PQ BT.2020.
        Encoding::ScRgb => {
            for c in &mut img.rgb {
                *c = pq_from_nits(bt2020([c[0] * 80.0, c[1] * 80.0, c[2] * 80.0]));
            }
            img.pq = true;
        }
        Encoding::Pq => {}
        Encoding::Gamma | Encoding::Srgb => {
            for c in &mut img.rgb {
                *c = c.map(|v| v.clamp(0.0, 1.0));
            }
        }
    }
    Ok(img)
}

/// An SDR picture as PQ BT.2020, SDR white at 203 nits (BT.2408).
fn to_pq(img: &mut Image, encoding: Encoding) {
    if img.pq {
        return;
    }
    for c in &mut img.rgb {
        let lin = c.map(|v| match encoding {
            Encoding::Srgb => {
                if v <= 0.04045 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            }
            _ => v.powf(2.4),
        });
        *c = pq_from_nits(bt2020(lin.map(|v| v * 203.0)));
    }
    img.pq = true;
    img.deep = true;
}

fn bt2020(c: [f32; 3]) -> [f32; 3] {
    [
        0.6274 * c[0] + 0.3293 * c[1] + 0.0433 * c[2],
        0.0691 * c[0] + 0.9195 * c[1] + 0.0114 * c[2],
        0.0164 * c[0] + 0.0880 * c[1] + 0.8956 * c[2],
    ]
}

fn pq_from_nits(c: [f32; 3]) -> [f32; 3] {
    c.map(|n| {
        let y = (n.max(0.0) / 10000.0).min(1.0);
        let (m1, m2, c1, c2, c3) = (0.159_301_76, 78.84375, 0.8359375, 18.851_563, 18.6875);
        let p = y.powf(m1);
        ((c1 + c2 * p) / (1.0 + c3 * p)).powf(m2)
    })
}

/// `img` scaled (bilinear) to `height` rows, its shape kept.
fn scaled(img: &Image, height: u32) -> Image {
    let width = ((img.width as f64 * height as f64 / img.height as f64).round() as u32).max(1);
    let mut rgb = Vec::with_capacity((width * height) as usize);
    let (sx, sy) = (img.width as f32 / width as f32, img.height as f32 / height as f32);
    let at = |x: i64, y: i64| {
        img.rgb[(y.clamp(0, img.height as i64 - 1) * img.width as i64 + x.clamp(0, img.width as i64 - 1)) as usize]
    };
    for y in 0..height {
        let fy = (y as f32 + 0.5) * sy - 0.5;
        let (y0, ty) = (fy.floor() as i64, fy - fy.floor());
        for x in 0..width {
            let fx = (x as f32 + 0.5) * sx - 0.5;
            let (x0, tx) = (fx.floor() as i64, fx - fx.floor());
            let (a, b, c, d) = (at(x0, y0), at(x0 + 1, y0), at(x0, y0 + 1), at(x0 + 1, y0 + 1));
            rgb.push(std::array::from_fn(|i| {
                (a[i] * (1.0 - tx) + b[i] * tx) * (1.0 - ty) + (c[i] * (1.0 - tx) + d[i] * tx) * ty
            }));
        }
    }
    Image { width, height, rgb, pq: img.pq, deep: img.deep }
}

fn side_by_side(a: &Image, b: &Image) -> Image {
    let (width, height) = (a.width + b.width, a.height.max(b.height));
    let mut rgb = vec![[0.0; 3]; (width * height) as usize];
    for (img, x0) in [(a, 0), (b, a.width)] {
        for y in 0..img.height {
            let src = &img.rgb[(y * img.width) as usize..][..img.width as usize];
            rgb[(y * width + x0) as usize..][..img.width as usize].copy_from_slice(src);
        }
    }
    Image { width, height, rgb, pq: a.pq, deep: a.deep || b.deep }
}

/// Contrast-adaptive sharpening, as the display shader draws it (video.wgsl's `cas`), on
/// the picture's own coded values.
fn sharpen(img: &mut Image, amount: f32) {
    if amount <= 0.0 {
        return;
    }
    let (w, h) = (img.width as i64, img.height as i64);
    let src = img.rgb.clone();
    let at = |x: i64, y: i64| src[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
    // 5 at most: at 4 a flat picture would divide by nothing.
    let div = 8.0 + (5.0 - 8.0) * amount.min(1.0);
    for y in 0..h {
        for x in 0..w {
            let (c, n, s, e, wst) = (at(x, y), at(x, y - 1), at(x, y + 1), at(x + 1, y), at(x - 1, y));
            img.rgb[(y * w + x) as usize] = std::array::from_fn(|i| {
                let lo = c[i].min(n[i]).min(s[i]).min(e[i]).min(wst[i]);
                let hi = c[i].max(n[i]).max(s[i]).max(e[i]).max(wst[i]);
                let room = lo.min(1.0 - hi.min(1.0));
                let amp = (room / hi.max(1.0 / 1024.0)).clamp(0.0, 1.0).sqrt();
                let k = -amp / div;
                ((c[i] + (n[i] + s[i] + e[i] + wst[i]) * k) / (1.0 + 4.0 * k)).max(0.0)
            });
        }
    }
}

fn save(img: &Image, path: &Path) -> Result<()> {
    let file = std::fs::File::create(path)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), img.width, img.height);
    enc.set_color(png::ColorType::Rgb);
    if img.deep || img.pq {
        enc.set_depth(png::BitDepth::Sixteen);
        let mut w = enc.write_header()?;
        if img.pq {
            // BT.2020 primaries, PQ, RGB, full range.
            w.write_chunk(png::chunk::ChunkType(*b"cICP"), &[9, 16, 0, 1])?;
        }
        let mut data = Vec::with_capacity(img.rgb.len() * 6);
        for c in &img.rgb {
            for v in c {
                data.extend_from_slice(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes());
            }
        }
        w.write_image_data(&data)?;
    } else {
        let mut w = enc.write_header()?;
        let data: Vec<u8> = img.rgb.iter().flat_map(|c| c.map(|v| (v * 255.0).round() as u8)).collect();
        w.write_image_data(&data)?;
    }
    Ok(())
}

/// How the picture's drawn on screen, so a screenshot matches.
pub struct Look {
    /// The enhanced picture's sharpening.
    pub sharpen: f32,
    /// Quarter turns clockwise to stand it upright.
    pub turns: u32,
}

/// Saves a screenshot of `kind` from the pictures read back (sharpened and turned as
/// `look` says, as on screen), to `folder`, named after the video and the time. Returns where.
pub fn take(
    kind: ShotKind,
    enhanced: &Picture,
    original: Option<&Picture>,
    look: Look,
    folder: &Path,
    video: &Path,
    at: f64,
) -> Result<PathBuf> {
    // Upright, as shown.
    let upright = |img: Image| -> Image {
        let (rgb, width, height) = crate::source::turned(&img.rgb, img.width, img.height, look.turns);
        Image { width, height, rgb, ..img }
    };
    let shown = || -> Result<Image> {
        let mut img = image(enhanced)?;
        sharpen(&mut img, look.sharpen);
        Ok(upright(img))
    };
    let img = match kind {
        ShotKind::Enhanced => shown()?,
        ShotKind::Original => upright(image(original.ok_or_else(|| anyhow::anyhow!("the original isn't to hand"))?)?),
        ShotKind::SideBySide => {
            let o = original.ok_or_else(|| anyhow::anyhow!("the original isn't to hand"))?;
            let (mut a, mut b) = (upright(image(o)?), shown()?);
            if a.pq != b.pq {
                to_pq(&mut a, o.encoding);
                to_pq(&mut b, enhanced.encoding);
            }
            side_by_side(&scaled(&a, b.height), &b)
        }
    };
    std::fs::create_dir_all(folder)?;
    let stem = video.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    let ms = (at.max(0.0) * 1000.0).round() as u64;
    let time = format!("{:02}-{:02}-{:02}.{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, ms % 1000);
    let tag = match kind {
        ShotKind::Enhanced => "enhanced",
        ShotKind::Original => "original",
        ShotKind::SideBySide => "side by side",
    };
    let mut path = folder.join(format!("{stem} {time} {tag}.png"));
    let mut n = 2;
    while path.exists() {
        path = folder.join(format!("{stem} {time} {tag} ({n}).png"));
        n += 1;
    }
    save(&img, &path)?;
    Ok(path)
}

/// Where screenshots go unless the user's said: the pictures folder's "Sharpsight".
pub fn default_folder() -> PathBuf {
    if let Some(d) = std::env::var_os("SHARPSIGHT_SHOTS") {
        return PathBuf::from(d);
    }
    #[cfg(windows)]
    let pictures = std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join("Pictures"));
    #[cfg(not(windows))]
    let pictures = std::env::var_os("XDG_PICTURES_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Pictures")));
    pictures.unwrap_or_else(std::env::temp_dir).join("Sharpsight")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_points() {
        // 0 nits is 0; 100 nits is about 0.508; 10000 is 1.
        assert!(pq_from_nits([0.0; 3])[0] < 1e-5);
        assert!((pq_from_nits([100.0; 3])[0] - 0.508).abs() < 0.002);
        assert!((pq_from_nits([10000.0; 3])[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn sharpening_lifts_detail_and_leaves_flat_alone() {
        let flat = || Image { width: 3, height: 3, rgb: vec![[0.5; 3]; 9], pq: false, deep: false };
        let mut f = flat();
        sharpen(&mut f, 1.0);
        assert!(f.rgb.iter().all(|c| (c[0] - 0.5).abs() < 1e-6));
        let mut d = flat();
        d.rgb[4] = [0.6; 3];
        sharpen(&mut d, 1.0);
        assert!(d.rgb[4][0] > 0.6, "the bright pixel's brighter: {}", d.rgb[4][0]);
        assert!(d.rgb[1][0] < 0.5, "its neighbours darker: {}", d.rgb[1][0]);
    }

    #[test]
    fn side_by_side_scales_the_original() {
        let a = Image { width: 2, height: 1, rgb: vec![[0.0; 3], [1.0; 3]], pq: false, deep: false };
        let b = Image { width: 8, height: 4, rgb: vec![[0.5; 3]; 32], pq: false, deep: false };
        let s = side_by_side(&scaled(&a, 4), &b);
        assert_eq!((s.width, s.height), (16, 4));
        assert_eq!(s.rgb[0], [0.0; 3]);
        assert_eq!(s.rgb[7], [1.0; 3]);
        assert_eq!(s.rgb[8], [0.5; 3]);
    }
}
