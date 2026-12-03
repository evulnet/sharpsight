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

#[cfg(test)]
mod tests {
    use super::*;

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
