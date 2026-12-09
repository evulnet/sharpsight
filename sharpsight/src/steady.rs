//! Steadying shaky video (beta): how far the camera moved since the last frame, from a
//! small copy of each frame's luma, and a crop window that follows the shake but not the
//! camera's intended moves, so the shake is taken out and pans are kept.
//!
//! The motion is the whole picture's shift (no turning or zooming): blocks of the small
//! picture are matched against the last one's, coarse to fine with a sub-sample step at
//! the end, and the median of the blocks' shifts is taken, so things moving on their own
//! in front of the camera don't count. Only shifts are taken out: a shake that turns the
//! camera stays.

/// The small picture's width (its height keeps the video's shape).
pub const SMALL_W: u32 = 480;

/// How far each block's searched at half the small picture's size, each way (12 samples
/// of the small picture: a fortieth of the width a frame).
const RADIUS: i32 = 6;
/// The blocks, across and down.
const BLOCKS: (usize, usize) = (12, 7);
/// A block's side at half size; at the small picture's size it's twice that.
const SIDE: usize = 12;
/// Blocks flatter than this (luma's standard deviation, of 255) have nothing to match.
const FLAT: f32 = 3.0;
/// A mean difference (of 255) for the best match above which it's a cut, not a move.
const CUT: f32 = 30.0;

/// A luma picture, a byte a sample.
pub struct Small<'a> {
    pub width: usize,
    pub height: usize,
    pub luma: &'a [u8],
}

impl Small<'_> {
    fn at(&self, x: usize, y: usize) -> u8 {
        self.luma[y * self.width + x]
    }
}

fn half(s: &Small) -> (Vec<u8>, usize, usize) {
    let (w, h) = (s.width / 2, s.height / 2);
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let sum = s.at(2 * x, 2 * y) as u32
                + s.at(2 * x + 1, 2 * y) as u32
                + s.at(2 * x, 2 * y + 1) as u32
                + s.at(2 * x + 1, 2 * y + 1) as u32;
            out.push(((sum + 2) / 4) as u8);
        }
    }
    (out, w, h)
}

/// The sum of absolute differences of a `side` square at (x, y) in `a` and at (x + dx,
/// y + dy) in `b` (both inside, as the caller checks).
#[allow(clippy::too_many_arguments)]
fn sad(a: &[u8], b: &[u8], w: usize, x: usize, y: usize, dx: i32, dy: i32, side: usize) -> u32 {
    let mut sum = 0u32;
    for r in 0..side {
        let ra = &a[(y + r) * w + x..][..side];
        let yb = (y + r) as i32 + dy;
        let xb = x as i32 + dx;
        let rb = &b[yb as usize * w + xb as usize..][..side];
        sum += ra.iter().zip(rb).map(|(p, q)| p.abs_diff(*q) as u32).sum::<u32>();
    }
    sum
}

fn flat(a: &[u8], w: usize, x: usize, y: usize, side: usize) -> bool {
    let (mut s, mut s2) = (0f32, 0f32);
    for r in 0..side {
        for &v in &a[(y + r) * w + x..][..side] {
            s += v as f32;
            s2 += (v as f32) * (v as f32);
        }
    }
    let n = (side * side) as f32;
    let var = s2 / n - (s / n) * (s / n);
    var < FLAT * FLAT
}

/// A parabola's lowest point through costs at -1, 0 and +1 (0 is the lowest of the three).
fn vertex(m: u32, c: u32, p: u32) -> f32 {
    let den = m as f32 - 2.0 * c as f32 + p as f32;
    if den <= 0.0 { 0.0 } else { (0.5 * (m as f32 - p as f32) / den).clamp(-0.5, 0.5) }
}

/// What a frame's motion since the last was.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Motion {
    /// The picture's content moved this far (samples of the small picture, right and down).
    Shift(f32, f32),
    /// Nothing to go on (flat, or too few blocks agree).
    Unknown,
    /// A different picture: a cut.
    Cut,
}

/// How the picture's content moved from `prev` to `cur` (the same size).
pub fn motion(prev: &Small, cur: &Small) -> Motion {
    let (w, h) = (cur.width, cur.height);
    if prev.width != w || prev.height != h || w < 64 || h < 64 {
        return Motion::Unknown;
    }
    let (pa, hw, hh) = half(prev);
    let (ca, _, _) = half(cur);
    let pad = RADIUS as usize + 1;
    if hw < 2 * pad + SIDE * 2 || hh < 2 * pad + SIDE * 2 {
        return Motion::Unknown;
    }
    let (nx, ny) = BLOCKS;
    let mut shifts = Vec::with_capacity(nx * ny);
    let mut costs = Vec::with_capacity(nx * ny);
    for by in 0..ny {
        for bx in 0..nx {
            // Blocks spread over the picture, clear of the search's reach at the edges.
            let x = pad + bx * (hw - 2 * pad - SIDE) / (nx - 1).max(1);
            let y = pad + by * (hh - 2 * pad - SIDE) / (ny - 1).max(1);
            if flat(&ca, hw, x, y, SIDE) {
                continue;
            }
            // Where in `prev` this block of `cur` was: the best of every shift in reach.
            let mut best = (u32::MAX, 0, 0);
            let mut total = 0u64;
            for dy in -RADIUS..=RADIUS {
                for dx in -RADIUS..=RADIUS {
                    let c = sad(&ca, &pa, hw, x, y, dx, dy, SIDE);
                    total += c as u64;
                    if c < best.0 {
                        best = (c, dx, dy);
                    }
                }
            }
            let n = ((2 * RADIUS + 1) * (2 * RADIUS + 1)) as f32;
            // A match no better than the rest (a repeating pattern, or a flat one) says
            // nothing.
            if best.0 as f32 > 0.7 * total as f32 / n {
                continue;
            }
            costs.push(best.0 as f32 / (SIDE * SIDE) as f32);
            // Then at full size: two samples either way of twice that, and a sub-sample step
            // from the best one's neighbours.
            let (fx, fy, side) = (2 * x, 2 * y, 2 * SIDE);
            const N: usize = 5;
            let mut grid = [[u32::MAX; N]; N];
            let mut fine = (u32::MAX, 0usize, 0usize);
            let inside = |d: i32, at: usize, len: usize| {
                let p = at as i32 + d;
                p >= 0 && (p as usize) + side <= len
            };
            for (j, row) in grid.iter_mut().enumerate() {
                for (i, cell) in row.iter_mut().enumerate() {
                    let (dx, dy) = (2 * best.1 + i as i32 - 2, 2 * best.2 + j as i32 - 2);
                    if !inside(dx, fx, w) || !inside(dy, fy, h) {
                        continue;
                    }
                    *cell = sad(cur.luma, prev.luma, w, fx, fy, dx, dy, side);
                    if *cell < fine.0 {
                        fine = (*cell, i, j);
                    }
                }
            }
            if fine.0 == u32::MAX {
                continue;
            }
            let (i, j) = (fine.1, fine.2);
            let step = |m: u32, c: u32, p: u32| if m == u32::MAX || p == u32::MAX { 0.0 } else { vertex(m, c, p) };
            let sx = (2 * best.1 + i as i32 - 2) as f32
                + if (1..N - 1).contains(&i) { step(grid[j][i - 1], grid[j][i], grid[j][i + 1]) } else { 0.0 };
            let sy = (2 * best.2 + j as i32 - 2) as f32
                + if (1..N - 1).contains(&j) { step(grid[j - 1][i], grid[j][i], grid[j + 1][i]) } else { 0.0 };
            // The block was at (x + sx, y + sy) in `prev`: the content moved by minus that.
            shifts.push((-sx, -sy));
        }
    }
    if costs.len() >= 6 {
        costs.sort_by(f32::total_cmp);
        if costs[costs.len() / 2] > CUT {
            return Motion::Cut;
        }
    }
    if shifts.len() < 6 {
        return Motion::Unknown;
    }
    let median = |mut v: Vec<f32>| {
        v.sort_by(f32::total_cmp);
        v[v.len() / 2]
    };
    let mx = median(shifts.iter().map(|s| s.0).collect());
    let my = median(shifts.iter().map(|s| s.1).collect());
    // Enough of the blocks must agree: otherwise it's mostly things moving on their own.
    let agree: Vec<&(f32, f32)> = shifts.iter().filter(|s| (s.0 - mx).abs() < 1.5 && (s.1 - my).abs() < 1.5).collect();
    if agree.len() * 3 < shifts.len() {
        return Motion::Unknown;
    }
    // Their average: each block's measure is a little out, and averaging takes most of that off.
    let n = agree.len() as f32;
    Motion::Shift(agree.iter().map(|s| s.0).sum::<f32>() / n, agree.iter().map(|s| s.1).sum::<f32>() / n)
}

/// The crop window's place: it follows the shake (so the picture in it holds still) but
/// drifts back to the middle, and the camera's own steady moves (pans) aren't followed.
#[derive(Debug, Default)]
pub struct Steady {
    last: Option<(Vec<u8>, usize, usize)>,
    /// The camera's intended motion, as the recent average of the shifts (samples a frame).
    pan: (f32, f32),
    /// The window's offset from the middle (samples of the small picture).
    offset: (f32, f32),
}

impl Steady {
    /// Forgets the frames before (after a seek, or when it's turned on).
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Takes the next frame's small picture, `frame_time` seconds after the last; with the
    /// window `margin` (a fraction of the picture, each side) inside the picture. Returns
    /// the window's offset from the middle, as fractions of the picture's width and height.
    pub fn next(&mut self, cur: &Small, frame_time: f64, margin: f32) -> (f32, f32) {
        let m = match &self.last {
            Some((luma, w, h)) => motion(&Small { width: *w, height: *h, luma }, cur),
            None => Motion::Unknown,
        };
        self.last = Some((cur.luma.to_vec(), cur.width, cur.height));
        let dt = frame_time.clamp(1.0 / 240.0, 0.2) as f32;
        // The pan's the shifts' average over about a second; the window comes back to the
        // middle over about two.
        let follow = 1.0 - (-dt / 1.0).exp();
        let back = (-dt / 2.0).exp();
        match m {
            Motion::Cut => {
                self.pan = (0.0, 0.0);
                self.offset = (0.0, 0.0);
            }
            Motion::Unknown => {
                self.offset = (self.offset.0 * back, self.offset.1 * back);
            }
            Motion::Shift(x, y) => {
                self.pan.0 += follow * (x - self.pan.0);
                self.pan.1 += follow * (y - self.pan.1);
                self.offset.0 = back * (self.offset.0 + x - self.pan.0);
                self.offset.1 = back * (self.offset.1 + y - self.pan.1);
            }
        }
        let (mx, my) = (margin * cur.width as f32, margin * cur.height as f32);
        self.offset = (self.offset.0.clamp(-mx, mx), self.offset.1.clamp(-my, my));
        (self.offset.0 / cur.width as f32, self.offset.1 / cur.height as f32)
    }
}

/// The margin (each side, a fraction of the picture) for a strength of 0 to 1: how far the
/// window can move, and how much is cropped off (2% to 8%).
pub fn margin(strength: f32) -> f32 {
    0.02 + 0.06 * strength.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A textured picture (smooth noise), `w` by `h`, seen shifted by (sx, sy) samples
    /// (the content moved right and down by that), sampled bilinearly.
    fn picture(w: usize, h: usize, sx: f32, sy: f32) -> Vec<u8> {
        let tex = |x: f32, y: f32| -> f32 {
            let v = (x * 0.31).sin() * (y * 0.23).cos() + (x * 0.071 + y * 0.113).sin() + ((x * 0.017).cos() * 2.0);
            128.0 + 40.0 * v
        };
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(tex(x as f32 - sx, y as f32 - sy).clamp(0.0, 255.0) as u8);
            }
        }
        out
    }

    #[test]
    fn a_shift_is_measured() {
        let (w, h) = (480, 270);
        let a = picture(w, h, 0.0, 0.0);
        for (sx, sy) in [(3.0, -2.0), (10.5, 4.25), (-7.0, 9.0), (0.0, 0.0)] {
            let b = picture(w, h, sx, sy);
            match motion(&Small { width: w, height: h, luma: &a }, &Small { width: w, height: h, luma: &b }) {
                Motion::Shift(x, y) => {
                    assert!((x - sx).abs() < 0.35 && (y - sy).abs() < 0.35, "{sx},{sy}: got {x},{y}")
                }
                m => panic!("{sx},{sy}: {m:?}"),
            }
        }
    }

    #[test]
    fn a_different_picture_is_a_cut_and_flat_is_unknown() {
        let (w, h) = (480, 270);
        let a = picture(w, h, 0.0, 0.0);
        let b: Vec<u8> = a.iter().enumerate().map(|(i, _)| ((i * 7919) % 251) as u8).collect();
        let s = |l| Small { width: w, height: h, luma: l };
        assert!(matches!(motion(&s(&a), &s(&b)), Motion::Cut | Motion::Unknown));
        let flat = vec![100u8; w * h];
        assert_eq!(motion(&s(&flat), &s(&flat)), Motion::Unknown);
    }

    #[test]
    fn shake_is_taken_out_and_a_pan_is_kept() {
        let (w, h) = (480, 270);
        let mut st = Steady::default();
        // A steady pan of 2 samples a frame, with a shake of +-3 on top every other frame.
        let mut pos = 0.0f32;
        let mut seen = Vec::new();
        for i in 0..90 {
            pos += 2.0;
            let shake = if i % 2 == 0 { 3.0 } else { -3.0 };
            let luma = picture(w, h, pos + shake, 0.0);
            let (ox, _) = st.next(&Small { width: w, height: h, luma: &luma }, 1.0 / 30.0, 0.08);
            // Where the content is in the window: its shift less the window's.
            seen.push(pos + shake - ox * w as f32);
        }
        // Late on, frame to frame the picture moves by about the pan alone.
        let steps: Vec<f32> = seen.windows(2).skip(60).map(|p| p[1] - p[0]).collect();
        for s in &steps {
            assert!((s - 2.0).abs() < 1.5, "steps {steps:?}");
        }
    }

    /// A real shaky clip: SHARPSIGHT_STEADY_CLIP is a folder with small.gray (480 x 200
    /// frames of luma, from 1920 x 800 ones) and shake.txt (each frame's camera shift,
    /// full-size samples). Prints how much shake's left, as the frame to frame change in
    /// where the picture's seen, its average size beside the clip's own.
    #[test]
    #[ignore]
    fn a_shaky_clip() {
        let Ok(dir) = std::env::var("SHARPSIGHT_STEADY_CLIP") else { return };
        let dir = std::path::Path::new(&dir);
        let (w, h, full) = (480usize, 200usize, 1920.0f32);
        let luma = std::fs::read(dir.join("small.gray")).unwrap();
        let shake: Vec<(f32, f32)> = std::fs::read_to_string(dir.join("shake.txt"))
            .unwrap()
            .lines()
            .map(|l| {
                let mut v = l.split_whitespace().map(|x| x.parse::<f32>().unwrap());
                (v.next().unwrap(), v.next().unwrap())
            })
            .collect();
        for strength in [0.0, 0.5, 1.0] {
            let mut st = Steady::default();
            let (mut raw, mut seen) = (Vec::new(), Vec::new());
            for (i, frame) in luma.chunks(w * h).enumerate() {
                let (ox, oy) = st.next(&Small { width: w, height: h, luma: frame }, 1.0 / 24.0, margin(strength));
                // The content moves against the camera; the window moves with it.
                let (cx, cy) = (-shake[i].0, -shake[i].1);
                raw.push((cx, cy));
                seen.push((cx - ox * full, cy - oy * full * h as f32 / w as f32));
            }
            // Shake: the change from frame to frame less its average over half a second
            // (what's left of the pan).
            let jitter = |p: &[(f32, f32)]| {
                let d: Vec<(f32, f32)> = p.windows(2).map(|q| (q[1].0 - q[0].0, q[1].1 - q[0].1)).collect();
                let mut sum = 0.0;
                for i in 6..d.len() - 6 {
                    let (ax, ay) = d[i - 6..i + 6].iter().fold((0.0, 0.0), |a, v| (a.0 + v.0 / 12.0, a.1 + v.1 / 12.0));
                    sum += ((d[i].0 - ax).powi(2) + (d[i].1 - ay).powi(2)).sqrt();
                }
                sum / (d.len() - 12) as f32
            };
            println!(
                "strength {strength}: shake {:.2} samples a frame, steadied {:.2}",
                jitter(&raw[1..]),
                jitter(&seen[1..])
            );
        }
    }
}
