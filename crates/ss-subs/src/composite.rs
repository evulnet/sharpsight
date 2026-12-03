//! Turning libass's output (alpha masks, each in one colour) into premultiplied RGBA bitmaps.
//!
//! libass gives a glyph run's shadow, outline and fill as separate masks that overlap
//! exactly, back to front. Rather than make the GPU blend dozens of overlapping quads in
//! order, overlapping (or nearly touching) masks are grouped and each group is composited
//! into one bitmap here, so the bitmaps handed on never overlap.

use crate::Bitmap;

/// One `ASS_Image`, borrowed.
pub(crate) struct Mask<'a> {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub stride: usize,
    /// Coverage, `stride` bytes a row (the last row may be just `w` long).
    pub data: &'a [u8],
    /// 0xRRGGBBTT, TT being transparency (0 is opaque), as libass gives it.
    pub color: u32,
}

/// Masks closer than this are put in one bitmap: one upload of a little empty space is
/// cheaper than another quad.
const GAP: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Bounds {
    fn near(&self, o: &Bounds) -> bool {
        self.x0 - GAP < o.x1 && o.x0 - GAP < self.x1 && self.y0 - GAP < o.y1 && o.y0 - GAP < self.y1
    }

    fn union(&self, o: &Bounds) -> Bounds {
        Bounds { x0: self.x0.min(o.x0), y0: self.y0.min(o.y0), x1: self.x1.max(o.x1), y1: self.y1.max(o.y1) }
    }
}

/// Composites `masks` (back to front) into non-overlapping bitmaps, clipped to a
/// `width` x `height` display.
pub(crate) fn composite(masks: &[Mask], width: u32, height: u32) -> Vec<Bitmap> {
    let (dw, dh) = (width as i32, height as i32);
    let clipped: Vec<(usize, Bounds)> = masks
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let b = Bounds {
                x0: m.x.max(0),
                y0: m.y.max(0),
                x1: (m.x + m.w as i32).min(dw),
                y1: (m.y + m.h as i32).min(dh),
            };
            (b.x0 < b.x1 && b.y0 < b.y1 && m.color & 0xff != 0xff).then_some((i, b))
        })
        .collect();

    // Group: each mask joins every group it's near, and merged groups may then reach others.
    let mut groups: Vec<(Bounds, Vec<usize>)> = Vec::new();
    for (i, b) in clipped {
        let mut bounds = b;
        let mut members = vec![i];
        loop {
            let before = groups.len();
            let mut k = 0;
            while k < groups.len() {
                if groups[k].0.near(&bounds) {
                    let (gb, gm) = groups.swap_remove(k);
                    bounds = bounds.union(&gb);
                    members.extend(gm);
                } else {
                    k += 1;
                }
            }
            if groups.len() == before {
                break;
            }
        }
        groups.push((bounds, members));
    }
    groups.sort_by_key(|(b, _)| (b.y0, b.x0));

    groups
        .into_iter()
        .map(|(b, mut members)| {
            // Back to front, as libass ordered them.
            members.sort_unstable();
            let (w, h) = ((b.x1 - b.x0) as u32, (b.y1 - b.y0) as u32);
            let mut rgba = vec![0u8; w as usize * h as usize * 4];
            for i in members {
                blend(&mut rgba, w, b.x0, b.y0, &b, &masks[i]);
            }
            Bitmap { x: b.x0, y: b.y0, w, h, rgba }
        })
        .collect()
}

/// x / 255, rounded, for x up to 255 * 255.
#[inline]
pub(crate) fn div255(x: u32) -> u32 {
    (x + 128 + ((x + 128) >> 8)) >> 8
}

/// Blends one mask "over" a premultiplied canvas whose top left is (`ox`, `oy`), within `clip`.
fn blend(canvas: &mut [u8], canvas_w: u32, ox: i32, oy: i32, clip: &Bounds, m: &Mask) {
    let [r, g, b, t] = m.color.to_be_bytes();
    let opacity = 255 - t as u32;
    let x0 = m.x.max(clip.x0);
    let x1 = (m.x + m.w as i32).min(clip.x1);
    let y0 = m.y.max(clip.y0);
    let y1 = (m.y + m.h as i32).min(clip.y1);
    for y in y0..y1 {
        let src_row = (y - m.y) as usize * m.stride;
        let dst_row = (y - oy) as usize * canvas_w as usize * 4;
        for x in x0..x1 {
            let Some(&cov) = m.data.get(src_row + (x - m.x) as usize) else { continue };
            if cov == 0 {
                continue;
            }
            let a = div255(cov as u32 * opacity);
            if a == 0 {
                continue;
            }
            let d = dst_row + (x - ox) as usize * 4;
            let px = &mut canvas[d..d + 4];
            let keep = 255 - a;
            // Premultiplied "over": src + dst * (1 - src alpha).
            px[0] = (div255(r as u32 * a) + div255(px[0] as u32 * keep)).min(255) as u8;
            px[1] = (div255(g as u32 * a) + div255(px[1] as u32 * keep)).min(255) as u8;
            px[2] = (div255(b as u32 * a) + div255(px[2] as u32 * keep)).min(255) as u8;
            px[3] = (a + div255(px[3] as u32 * keep)).min(255) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(x: i32, y: i32, w: u32, h: u32, data: &[u8], color: u32) -> Mask<'_> {
        Mask { x, y, w, h, stride: w as usize, data, color }
    }

    #[test]
    fn div255_is_exact_rounding() {
        for x in 0..=255 * 255 {
            assert_eq!(div255(x), (x as f64 / 255.0).round() as u32, "{x}");
        }
    }

    #[test]
    fn colour_alpha_is_transparency() {
        let full = [255u8; 1];
        // Opaque red, then half-transparent (TT = 0x80) green.
        let out = composite(&[mask(0, 0, 1, 1, &full, 0xff000000)], 4, 4);
        assert_eq!(out[0].rgba, [255, 0, 0, 255]);
        let out = composite(&[mask(0, 0, 1, 1, &full, 0x00ff0080)], 4, 4);
        assert_eq!(out[0].rgba, [0, 127, 0, 127]);
        // Fully transparent colour: nothing at all.
        assert!(composite(&[mask(0, 0, 1, 1, &full, 0xffffffff)], 4, 4).is_empty());
    }

    #[test]
    fn coverage_scales_premultiplied_colour() {
        let half = [128u8];
        let out = composite(&[mask(1, 1, 1, 1, &half, 0xffffff00)], 4, 4);
        assert_eq!((out[0].x, out[0].y, out[0].w, out[0].h), (1, 1, 1, 1));
        assert_eq!(out[0].rgba, [128, 128, 128, 128]);
    }

    #[test]
    fn overlapping_masks_blend_in_order() {
        // A black outline under a white fill: where both cover fully, the fill wins; where
        // the fill is half, it's half white over black.
        let outline = [255u8, 255];
        let fill = [255u8, 128];
        let out = composite(&[mask(0, 0, 2, 1, &outline, 0x0000_0000), mask(0, 0, 2, 1, &fill, 0xffffff00)], 8, 8);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].rgba, [255, 255, 255, 255, 128, 128, 128, 255]);
    }

    #[test]
    fn distant_masks_stay_apart_and_near_ones_merge() {
        let one = [255u8];
        let out = composite(
            &[
                mask(0, 0, 1, 1, &one, 0xffffff00),
                mask(5, 0, 1, 1, &one, 0xffffff00),
                mask(100, 100, 1, 1, &one, 0xffffff00),
            ],
            200,
            200,
        );
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].x, out[0].w), (0, 6));
        assert_eq!((out[1].x, out[1].y), (100, 100));
        // A mask bridging two groups joins them all.
        let out = composite(
            &[
                mask(0, 0, 1, 1, &one, 0xffffff00),
                mask(40, 0, 1, 1, &one, 0xffffff00),
                mask(0, 0, 41, 1, &[255; 41], 0),
            ],
            200,
            200,
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].w, 41);
    }

    #[test]
    fn clipped_to_the_display() {
        let data = [255u8; 9];
        let out = composite(&[mask(-1, -1, 3, 3, &data, 0xffffff00)], 1, 1);
        assert_eq!((out[0].x, out[0].y, out[0].w, out[0].h), (0, 0, 1, 1));
    }
}
