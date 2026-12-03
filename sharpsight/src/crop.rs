//! Black bars: found in the luma of a frame now and then, and settled on only once they've
//! held still a while (and given up at once if the picture's seen in them), so a dark scene
//! doesn't get cut into.

/// Bars, in samples: left, top, right, bottom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Bars {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

impl Bars {
    pub fn is_none(&self) -> bool {
        *self == Bars::default()
    }

    /// Within `b` on every side (cuts no more than it).
    fn inside(&self, b: &Bars) -> bool {
        self.left <= b.left && self.top <= b.top && self.right <= b.right && self.bottom <= b.bottom
    }

    fn near(&self, b: &Bars, slack: u32) -> bool {
        let d = |a: u32, b: u32| a.abs_diff(b) <= slack;
        d(self.left, b.left) && d(self.top, b.top) && d(self.right, b.right) && d(self.bottom, b.bottom)
    }

    fn least(&self, b: &Bars) -> Bars {
        Bars {
            left: self.left.min(b.left),
            top: self.top.min(b.top),
            right: self.right.min(b.right),
            bottom: self.bottom.min(b.bottom),
        }
    }
}

/// One picture's luma, as 8-bit values (`get(x, y)`), and how black's coded.
pub struct Luma<'a> {
    pub width: u32,
    pub height: u32,
    pub get: &'a dyn Fn(u32, u32) -> u8,
    pub black: u8,
}

/// The bars around this picture, or None if it's too dark to tell.
pub fn measure(l: &Luma) -> Option<Bars> {
    let thresh = l.black.saturating_add(14);
    let (w, h) = (l.width, l.height);
    if w < 16 || h < 16 {
        return None;
    }
    // A line's picture if more than 2% of it (every other sample) is above black.
    let row = |y: u32| (0..w).step_by(2).filter(|&x| (l.get)(x, y) > thresh).count() as u32 * 2 > w / 50;
    let col = |x: u32| (0..h).step_by(2).filter(|&y| (l.get)(x, y) > thresh).count() as u32 * 2 > h / 50;
    let top = (0..h / 3).find(|&y| row(y))?;
    let bottom = (h * 2 / 3..h).rev().find(|&y| row(y))?;
    let left = (0..w / 3).find(|&x| col(x))?;
    let right = (w * 2 / 3..w).rev().find(|&x| col(x))?;
    // Lines inside that are picture: too few and it's mostly dark, so not to be trusted.
    let lit = (top..=bottom).step_by(4).filter(|&y| row(y)).count() as u32 * 4;
    if lit < (bottom - top) / 2 {
        return None;
    }
    // Bars are cut a little short of the picture, on even lines (for 4:2:0).
    let even_up = |v: u32| v.saturating_sub(1) / 2 * 2;
    let bars =
        Bars { left: even_up(left), top: even_up(top), right: even_up(w - 1 - right), bottom: even_up(h - 1 - bottom) };
    // Bars of less than 1% aren't worth it (and are often just a soft edge).
    let keep = |b: u32, of: u32| if b * 100 < of { 0 } else { b };
    Some(Bars {
        left: keep(bars.left, w),
        top: keep(bars.top, h),
        right: keep(bars.right, w),
        bottom: keep(bars.bottom, h),
    })
}

/// Measurements agreeing this many times running (twice a second) change the crop to
/// cut more.
const SETTLE: usize = 5;

/// Settles on bars from measurements.
#[derive(Debug, Default)]
pub struct Finder {
    pub bars: Bars,
    recent: Vec<Bars>,
}

impl Finder {
    /// Takes a measurement; true if `bars` changed.
    pub fn add(&mut self, m: Option<Bars>) -> bool {
        let Some(m) = m else { return false };
        if !self.bars.inside(&m) {
            // Picture where the bars were: back off at once, as far as it shows.
            self.bars = self.bars.least(&m);
            self.recent.clear();
            return true;
        }
        if self.recent.last().is_some_and(|r| !r.near(&m, 4)) {
            self.recent.clear();
        }
        self.recent.push(m);
        if self.recent.len() >= SETTLE {
            let settled = self.recent.iter().fold(self.recent[0], |a, b| a.least(b));
            self.recent.clear();
            if settled != self.bars {
                self.bars = settled;
                return true;
            }
        }
        false
    }
}

/// A point on the picture as shown (fractions across and down its rectangle), in the
/// picture its own way up, when it's shown turned `turns` quarter turns clockwise (as the
/// display shader does it).
pub fn unturn(n: (f32, f32), turns: u32) -> (f32, f32) {
    match turns % 4 {
        1 => (n.1, 1.0 - n.0),
        2 => (1.0 - n.0, 1.0 - n.1),
        3 => (1.0 - n.1, n.0),
        _ => n,
    }
}

/// A move across the picture as shown, in the picture its own way up.
pub fn unturn_move(d: (f32, f32), turns: u32) -> (f32, f32) {
    match turns % 4 {
        1 => (d.1, -d.0),
        2 => (-d.0, -d.1),
        3 => (-d.1, d.0),
        _ => d,
    }
}

/// The crop a drag from `a` to `b` (fractions of the picture as shown) picks, as fractions
/// of the whole picture (left, top, width, height) when `shown` is the part of it on
/// screen; None for too small a one (a click).
pub fn chosen(a: (f32, f32), b: (f32, f32), turns: u32, shown: [f32; 4]) -> Option<[f32; 4]> {
    let c = |p: (f32, f32)| unturn((p.0.clamp(0.0, 1.0), p.1.clamp(0.0, 1.0)), turns);
    let (p, q) = (c(a), c(b));
    let (x0, y0, x1, y1) = (p.0.min(q.0), p.1.min(q.1), p.0.max(q.0), p.1.max(q.1));
    let r = [shown[0] + x0 * shown[2], shown[1] + y0 * shown[3], (x1 - x0) * shown[2], (y1 - y0) * shown[3]];
    (r[2] >= 0.02 && r[3] >= 0.02).then_some(r)
}

/// `region` dragged by `d` (fractions of itself, its own way up), kept on the picture.
pub fn dragged(region: [f32; 4], d: (f32, f32)) -> [f32; 4] {
    let x = (region[0] - d.0 * region[2]).clamp(0.0, (1.0 - region[2]).max(0.0));
    let y = (region[1] - d.1 * region[3]).clamp(0.0, (1.0 - region[3]).max(0.0));
    [x, y, region[2], region[3]]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crops_are_chosen_the_picture_s_way_up() {
        let all = [0.0, 0.0, 1.0, 1.0];
        let near = |a: [f32; 4], b: [f32; 4]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        // Upright: as dragged, either way.
        assert!(near(chosen((0.6, 0.5), (0.1, 0.2), 0, all).unwrap(), [0.1, 0.2, 0.5, 0.3]));
        // Shown a quarter turn clockwise, the shown top right is the picture's top left.
        let r = chosen((0.5, 0.0), (1.0, 0.5), 1, all).unwrap();
        assert!(near(r, [0.0, 0.0, 0.5, 0.5]), "{r:?}");
        let r = chosen((0.0, 0.0), (0.5, 0.25), 2, all).unwrap();
        assert!(near(r, [0.5, 0.75, 0.5, 0.25]), "{r:?}");
        // Within the part shown (black bars cut off).
        let r = chosen((0.0, 0.0), (0.5, 0.5), 0, [0.0, 0.1, 1.0, 0.8]).unwrap();
        assert!(near(r, [0.0, 0.1, 0.5, 0.4]), "{r:?}");
        assert_eq!(chosen((0.3, 0.3), (0.305, 0.4), 0, all), None);
        // Dragging right shows more of the left, up to the edge.
        let r = dragged([0.2, 0.2, 0.5, 0.5], (0.2, 0.0));
        assert!(near(r, [0.1, 0.2, 0.5, 0.5]), "{r:?}");
        assert!(near(dragged([0.2, 0.2, 0.5, 0.5], (-3.0, 3.0)), [0.5, 0.0, 0.5, 0.5]));
        assert_eq!(unturn_move((0.1, 0.0), 1), (0.0, -0.1));
    }

    fn picture(w: u32, h: u32, bars: Bars, value: impl Fn(u32, u32) -> u8) -> impl Fn(u32, u32) -> u8 {
        move |x, y| {
            if x < bars.left || y < bars.top || x >= w - bars.right || y >= h - bars.bottom {
                16 + ((x * 7 + y * 3) % 4) as u8
            } else {
                value(x, y)
            }
        }
    }

    #[test]
    fn finds_letterboxing() {
        let b = Bars { left: 0, top: 138, right: 0, bottom: 138 };
        let f = picture(1920, 1080, b, |x, y| (40 + (x + y) % 180) as u8);
        let m = measure(&Luma { width: 1920, height: 1080, get: &f, black: 16 }).unwrap();
        assert_eq!(m, Bars { left: 0, top: 136, right: 0, bottom: 136 });
        let b = Bars { left: 240, top: 0, right: 240, bottom: 0 };
        let f = picture(1920, 1080, b, |x, _| (60 + x % 100) as u8);
        let m = measure(&Luma { width: 1920, height: 1080, get: &f, black: 16 }).unwrap();
        assert_eq!(m, Bars { left: 238, top: 0, right: 238, bottom: 0 });
    }

    #[test]
    fn dark_pictures_arent_judged() {
        let f = picture(1920, 1080, Bars::default(), |x, y| if x == 900 && y > 500 { 200 } else { 18 });
        assert_eq!(measure(&Luma { width: 1920, height: 1080, get: &f, black: 16 }), None);
    }

    #[test]
    fn settles_slowly_and_backs_off_at_once() {
        let mut f = Finder::default();
        let wide = Bars { left: 0, top: 136, right: 0, bottom: 136 };
        for _ in 0..SETTLE - 1 {
            assert!(!f.add(Some(wide)));
        }
        assert!(f.add(Some(wide)));
        assert_eq!(f.bars, wide);
        // A frame lit to the top: the crop gives way.
        assert!(f.add(Some(Bars { top: 0, ..wide })));
        assert_eq!(f.bars, Bars { top: 0, ..wide });
        assert!(!f.add(None));
    }
}
