//! Picture subtitles (PGS from Blu-ray, VobSub from DVD): bitmaps made for a canvas, such
//! as 1920x1080 or 720x480, placed over the video and resampled to display pixels.

use crate::{Bitmap, Rect, Settings};

/// A subtitle bitmap's pixels.
#[derive(Clone, Copy, Debug)]
pub enum SourcePixels<'a> {
    /// A byte a pixel, indexing `palette`, whose entries are 0xAARRGGBB with straight alpha:
    /// FFmpeg's PAL8 subtitle rects (`data[0]`, `linesize[0]`, `data[1]`).
    Indexed { data: &'a [u8], stride: usize, palette: &'a [u32] },
    /// Straight (not premultiplied) RGBA, 4 bytes a pixel.
    Rgba { data: &'a [u8], stride: usize },
}

/// One bitmap of a subtitle, placed on its canvas.
#[derive(Clone, Copy, Debug)]
pub struct SourceRect<'a> {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub pixels: SourcePixels<'a>,
}

/// Places picture subtitles, with the same size and position settings as text.
#[derive(Clone, Debug, PartialEq)]
pub struct BitmapSubs {
    /// Size multiplier, about the subtitle's bottom centre (or top centre, for one in the
    /// top half of the picture).
    pub scale: f64,
    /// Moves subtitles in the bottom half up, by this percentage of the video's height.
    pub raise: f64,
}

impl Default for BitmapSubs {
    fn default() -> Self {
        Self { scale: 1.0, raise: 0.0 }
    }
}

impl BitmapSubs {
    /// The settings that apply from the player's subtitle settings.
    pub fn from_settings(s: &Settings) -> Self {
        Self { scale: s.scale, raise: s.raise }
    }

    /// `rects`, drawn on a `canvas_w` x `canvas_h` canvas that covers `video`, as bitmaps in
    /// a `display_w` x `display_h` display (clipped to it). Upscaling is bilinear;
    /// downscaling averages (a tent filter as wide as the scale), so neither aliases. The
    /// bitmaps overlap only if the rects do; draw them in order.
    pub fn place(
        &self,
        canvas_w: u32,
        canvas_h: u32,
        display_w: u32,
        display_h: u32,
        video: Rect,
        rects: &[SourceRect],
    ) -> Vec<Bitmap> {
        if canvas_w == 0 || canvas_h == 0 || video.w == 0 || video.h == 0 || rects.is_empty() {
            return Vec::new();
        }
        let sx = video.w as f64 / canvas_w as f64;
        let sy = video.h as f64 / canvas_h as f64;
        let k = self.scale.clamp(0.1, 10.0);

        // The rects of one subtitle scale together, about one anchor, so lines keep their spacing.
        let x0 = rects.iter().map(|r| r.x).min().unwrap_or(0) as f64;
        let x1 = rects.iter().map(|r| r.x + r.w as i32).max().unwrap_or(0) as f64;
        let y0 = rects.iter().map(|r| r.y).min().unwrap_or(0) as f64;
        let y1 = rects.iter().map(|r| r.y + r.h as i32).max().unwrap_or(0) as f64;
        let bottom = (y0 + y1) / 2.0 >= canvas_h as f64 / 2.0;
        let (ax, ay) = ((x0 + x1) / 2.0, if bottom { y1 } else { y0 });
        let lift = if bottom { self.raise.clamp(0.0, 100.0) / 100.0 * video.h as f64 } else { 0.0 };

        let clip = Rect::new(0, 0, display_w, display_h);
        rects
            .iter()
            .filter_map(|r| {
                let dx = video.x as f64 + (ax + (r.x as f64 - ax) * k) * sx;
                let dy = video.y as f64 + (ay + (r.y as f64 - ay) * k) * sy - lift;
                let src = premultiplied(r)?;
                resample(&src, r.w as usize, r.h as usize, dx, dy, sx * k, sy * k, clip)
            })
            .collect()
    }
}

/// A rect's pixels as premultiplied RGBA floats (0 to 1), or None if it has none.
fn premultiplied(r: &SourceRect) -> Option<Vec<f32>> {
    let (w, h) = (r.w as usize, r.h as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let mut out = vec![0f32; w * h * 4];
    let mut put = |i: usize, [cr, cg, cb, ca]: [u8; 4]| {
        let a = ca as f32 / 255.0;
        out[i * 4..i * 4 + 4].copy_from_slice(&[
            cr as f32 / 255.0 * a,
            cg as f32 / 255.0 * a,
            cb as f32 / 255.0 * a,
            a,
        ]);
    };
    match r.pixels {
        SourcePixels::Indexed { data, stride, palette } => {
            for y in 0..h {
                for x in 0..w {
                    let idx = *data.get(y * stride + x)? as usize;
                    let [a, cr, cg, cb] = palette.get(idx).copied().unwrap_or(0).to_be_bytes();
                    put(y * w + x, [cr, cg, cb, a]);
                }
            }
        }
        SourcePixels::Rgba { data, stride } => {
            for y in 0..h {
                for x in 0..w {
                    let p = data.get(y * stride + x * 4..y * stride + x * 4 + 4)?;
                    put(y * w + x, [p[0], p[1], p[2], p[3]]);
                }
            }
        }
    }
    Some(out)
}

/// Weights for one output pixel: the first source index and a weight per source pixel.
struct Taps {
    first: usize,
    weights: Vec<f32>,
}

/// The filter for each output pixel from `out0` to `out1` along one axis: a source of `n`
/// pixels drawn at `origin`, `scale` output pixels per source pixel. A tent filter: bilinear
/// when enlarging, as wide as a source pixel's footprint when shrinking. Weights are
/// normalised over the whole kernel, so beyond the edges counts as transparent and the edges
/// are smooth rather than cut.
fn taps(n: usize, origin: f64, scale: f64, out0: i32, out1: i32) -> Vec<Taps> {
    let radius = (1.0 / scale).max(1.0);
    (out0..out1)
        .map(|o| {
            let u = (o as f64 + 0.5 - origin) / scale - 0.5;
            let lo = (u - radius).ceil() as i64;
            let hi = (u + radius).floor() as i64;
            let mut total = 0.0;
            let mut first = None;
            let mut weights = Vec::new();
            for j in lo..=hi {
                let wgt = (1.0 - ((j as f64 - u) / radius).abs()).max(0.0);
                total += wgt;
                if j >= 0 && (j as usize) < n {
                    first.get_or_insert(j as usize);
                    weights.push(wgt as f32);
                }
            }
            if total > 0.0 {
                weights.iter_mut().for_each(|w| *w /= total as f32);
            }
            Taps { first: first.unwrap_or(0), weights }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn resample(src: &[f32], w: usize, h: usize, dx: f64, dy: f64, fx: f64, fy: f64, clip: Rect) -> Option<Bitmap> {
    let ox0 = (dx.floor() as i32).max(clip.x);
    let ox1 = ((dx + w as f64 * fx).ceil() as i32).min(clip.right());
    let oy0 = (dy.floor() as i32).max(clip.y);
    let oy1 = ((dy + h as f64 * fy).ceil() as i32).min(clip.bottom());
    if ox0 >= ox1 || oy0 >= oy1 {
        return None;
    }
    let (ow, oh) = ((ox1 - ox0) as usize, (oy1 - oy0) as usize);
    let hx = taps(w, dx, fx, ox0, ox1);
    let hy = taps(h, dy, fy, oy0, oy1);

    // Across, for every source row; then down.
    let mut across = vec![0f32; ow * h * 4];
    for y in 0..h {
        let row = &src[y * w * 4..(y + 1) * w * 4];
        for (x, t) in hx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for (k, &wgt) in t.weights.iter().enumerate() {
                let p = &row[(t.first + k) * 4..(t.first + k) * 4 + 4];
                for c in 0..4 {
                    acc[c] += p[c] * wgt;
                }
            }
            across[(y * ow + x) * 4..(y * ow + x) * 4 + 4].copy_from_slice(&acc);
        }
    }
    let mut rgba = vec![0u8; ow * oh * 4];
    for (y, t) in hy.iter().enumerate() {
        for x in 0..ow {
            let mut acc = [0f32; 4];
            for (k, &wgt) in t.weights.iter().enumerate() {
                let i = ((t.first + k) * ow + x) * 4;
                for c in 0..4 {
                    acc[c] += across[i + c] * wgt;
                }
            }
            let o = (y * ow + x) * 4;
            let a = acc[3].clamp(0.0, 1.0);
            for c in 0..3 {
                // Premultiplied colour can't exceed its alpha.
                rgba[o + c] = (acc[c].clamp(0.0, a) * 255.0 + 0.5) as u8;
            }
            rgba[o + 3] = (a * 255.0 + 0.5) as u8;
        }
    }
    if rgba.as_chunks::<4>().0.iter().all(|p| p[3] == 0) {
        return None;
    }
    Some(Bitmap { x: ox0, y: oy0, w: ow as u32, h: oh as u32, rgba })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        (0..w * h).flat_map(|_| rgba).collect()
    }

    #[test]
    fn one_to_one_is_exact_and_premultiplied() {
        let data = solid(4, 2, [200, 100, 0, 128]);
        let r = SourceRect { x: 10, y: 900, w: 4, h: 2, pixels: SourcePixels::Rgba { data: &data, stride: 16 } };
        let out = BitmapSubs::default().place(1920, 1080, 1920, 1080, Rect::new(0, 0, 1920, 1080), &[r]);
        assert_eq!(out.len(), 1);
        let b = &out[0];
        assert_eq!((b.x, b.y, b.w, b.h), (10, 900, 4, 2));
        // Interior pixels: 200 * 128/255 = 100.4, 100 * 128/255 = 50.2.
        assert_eq!(&b.rgba[4..8], &[100, 50, 0, 128]);
    }

    #[test]
    fn indexed_palette_is_argb() {
        let data = [1u8; 4];
        let palette = [0, 0xff00ff00];
        let r = SourceRect {
            x: 0,
            y: 0,
            w: 2,
            h: 2,
            pixels: SourcePixels::Indexed { data: &data, stride: 2, palette: &palette },
        };
        let out = BitmapSubs::default().place(2, 2, 2, 2, Rect::new(0, 0, 2, 2), &[r]);
        assert_eq!(&out[0].rgba[0..4], &[0, 255, 0, 255]);
    }

    #[test]
    fn scaled_onto_the_video_rect() {
        // A 1080p canvas onto a 4K video pillarboxed in a 21:9 display: 2x, offset by the bars.
        let data = solid(100, 50, [255, 255, 255, 255]);
        let r = SourceRect { x: 910, y: 1000, w: 100, h: 50, pixels: SourcePixels::Rgba { data: &data, stride: 400 } };
        let video = Rect::new(1120, 0, 3840, 2160);
        let out = BitmapSubs::default().place(1920, 1080, 6080, 2160, video, &[r]);
        let b = &out[0];
        assert_eq!((b.x, b.y, b.w, b.h), (1120 + 1820, 2000, 200, 100));
        // The middle is solid; the edge pixels are blended toward transparent.
        let mid = ((50 * 200 + 100) * 4) as usize;
        assert_eq!(&b.rgba[mid..mid + 4], &[255, 255, 255, 255]);
        assert!(b.rgba[3] < 255);
    }

    #[test]
    fn downscaling_averages() {
        // Alternate opaque and clear columns, halved: every output pixel is half covered.
        // (Away from the edges, which fade out.)
        let data: Vec<u8> = (0..8 * 8).flat_map(|i| if i % 2 == 0 { [255; 4] } else { [0; 4] }).collect();
        let r = SourceRect { x: 0, y: 0, w: 8, h: 8, pixels: SourcePixels::Rgba { data: &data, stride: 32 } };
        let out = BitmapSubs::default().place(8, 8, 4, 4, Rect::new(0, 0, 4, 4), &[r]);
        let b = &out[0];
        let a = b.rgba[(4 + 1) * 4 + 3];
        assert!((120..=135).contains(&a), "{a}");
    }

    #[test]
    fn scale_and_raise_keep_the_bottom_anchor() {
        let data = solid(200, 40, [255, 255, 255, 255]);
        let r = SourceRect { x: 860, y: 1000, w: 200, h: 40, pixels: SourcePixels::Rgba { data: &data, stride: 800 } };
        let subs = BitmapSubs { scale: 2.0, raise: 10.0 };
        let out = subs.place(1920, 1080, 1920, 1080, Rect::new(0, 0, 1920, 1080), &[r]);
        let b = &out[0];
        // Twice as big about (960, 1040), then up by 108.
        assert_eq!((b.x, b.w), (760, 400));
        assert_eq!((b.y, b.y + b.h as i32), (1040 - 80 - 108, 1040 - 108));
    }
}
