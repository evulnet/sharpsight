//! Auto: the best VSR level, and frame generation quality, that the GPU keeps up with.
//!
//! Each frame's GPU time is measured; when it runs past its share of the time between the
//! video's frames, a cheaper choice is made at once, and a dearer one only after a while
//! with room to spare (and not back to one that was just given up), so it settles rather
//! than swinging. What a choice not yet tried would cost is estimated from what the current
//! one measures, scaled by how much dearer it was on an RTX 5070 Ti at 4K.

use sharpsight_vfx::{FrameGenQuality, Level};

use crate::settings::Family;

/// One choice: VSR's level, and frame generation's quality (None: none made).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Choice {
    pub level: Level,
    pub frame_gen: Option<FrameGenQuality>,
}

impl Choice {
    /// `vsr` is the family VSR (or Sharpsight's own upscaler) runs with, if it does.
    pub fn label(&self, vsr: Option<Family>) -> String {
        let fg = match self.frame_gen {
            Some(q) => format!("frame generation {}", q.name()),
            None => "no frame generation".into(),
        };
        match (vsr, self.frame_gen.is_some()) {
            (Some(Family::Sharpsight), _) => {
                format!("Sharpsight's upscaler {}, {fg}", Family::Sharpsight.level_name(self.level))
            }
            (Some(f), _) => format!("VSR {}, {fg}", f.level_name(self.level)),
            (None, true) => fg,
            (None, false) => "nothing to choose".into(),
        }
    }
}

/// What the choices are among: they change with these.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Situation {
    pub family: Family,
    /// Frames to show for each of the video's (frame generation's wanted when over 1).
    pub multiplier: u32,
    /// The size VSR makes, if it runs.
    pub output: Option<(u32, u32)>,
}

/// The choices, best first.
fn ladder(s: &Situation) -> Vec<Choice> {
    let levels: &[Level] = match s.family {
        Family::Auto | Family::Standard | Family::HighBitrate => {
            &[Level::Ultra, Level::High, Level::Medium, Level::Low]
        }
        // Streaming only has two (Low and High round to them).
        Family::Streaming => &[Level::Ultra, Level::Medium],
        // Sharpsight's own: Ultra's network or Normal's.
        Family::Sharpsight => &[Level::Ultra, Level::High],
        Family::Bicubic => &[Level::High],
    };
    if s.multiplier < 2 {
        return levels.iter().map(|&level| Choice { level, frame_gen: None }).collect();
    }
    // High quality frame generation costs as much as VSR High: never worth it over VSR.
    let mut v: Vec<Choice> = levels
        .iter()
        .flat_map(|&level| {
            [FrameGenQuality::Medium, FrameGenQuality::Low].map(|q| Choice { level, frame_gen: Some(q) })
        })
        .collect();
    v.push(Choice { level: *levels.last().unwrap(), frame_gen: None });
    v
}

/// VSR's cost at 4K, ms (Standard; the others are near enough).
fn vsr_prior(l: Level) -> f32 {
    match l {
        Level::Low => 4.5,
        Level::Medium => 5.7,
        Level::High => 13.5,
        Level::Ultra => 16.5,
    }
}

/// One in-between's cost at 4K, ms.
fn fg_prior(q: FrameGenQuality) -> f32 {
    match q {
        FrameGenQuality::Low => 1.4,
        FrameGenQuality::Medium => 3.5,
        FrameGenQuality::High => 14.7,
    }
}

/// Of a 4K frame's cost, at `size` (not quite in proportion: some of it's the same at any).
fn size_scale(size: Option<(u32, u32)>) -> f32 {
    let px = size.map_or(3840.0 * 2160.0, |(w, h)| w as f32 * h as f32);
    0.3 + 0.7 * px / (3840.0 * 2160.0)
}

/// Run past this share of the time per frame, and a cheaper choice is made.
const OVER: f32 = 0.9;
/// A cheaper choice is one estimated to take no more than this share.
const FIT: f32 = 0.8;
/// A dearer one, this (and only after [`HOLD_UP`] with room to spare).
const ROOM: f32 = 0.7;
/// Frames measured after a change before it's judged (the first few are untimed or slow).
const SETTLE_FRAMES: u32 = 30;
const HOLD_UP: f64 = 5.0;
/// A choice given up isn't gone back to for this long.
const CEILING: f64 = 30.0;

/// One frame's measurements, ms.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// GPU time for the frame, all told (frame generation included).
    pub total: f32,
    /// VSR's upscaling, if it ran.
    pub upscale: Option<f32>,
    /// Frame generation, if it made any in-betweens.
    pub framegen: Option<f32>,
    /// Wall time between the video's frames, at the speed it's played.
    pub budget: f32,
}

#[derive(Debug, Default)]
pub struct Auto {
    situation: Option<Situation>,
    ladder: Vec<Choice>,
    at: usize,
    /// Since the last change: frames measured, and when it was (seconds).
    frames: u32,
    changed: f64,
    total: Ema,
    upscale: Ema,
    framegen: Ema,
    budget: Ema,
    /// Choices at this index or better aren't to be gone back to till then.
    ceiling: Option<(usize, f64)>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Ema(Option<f32>);

impl Ema {
    fn add(&mut self, v: f32) {
        self.0 = Some(self.0.map_or(v, |e| e + (v - e) * 0.1));
    }
}

impl Auto {
    /// What to use now, in `s`, with `budget` ms a frame; `now` is seconds on any steady
    /// clock.
    pub fn choose(&mut self, s: Situation, budget: f32, now: f64) -> Choice {
        if self.situation != Some(s) {
            *self = Self { ladder: ladder(&s), situation: Some(s), changed: now, ..Self::default() };
            // A first guess from the estimates alone: VSR's and the in-betweens' cost, plus
            // a couple of ms for the rest.
            self.at = (0..self.ladder.len())
                .find(|&i| self.estimate_from_priors(i) <= budget * ROOM)
                .unwrap_or(self.ladder.len() - 1);
        }
        self.ladder[self.at]
    }

    fn estimate_from_priors(&self, i: usize) -> f32 {
        let s = self.situation.expect("chosen");
        let c = self.ladder[i];
        let vsr = if s.output.is_some() && s.family != Family::Bicubic { vsr_prior(c.level) } else { 0.0 };
        let fg = c.frame_gen.map_or(0.0, |q| fg_prior(q) * (s.multiplier - 1) as f32);
        2.0 + (vsr + fg) * size_scale(s.output)
    }

    /// How long choice `i` would take, from what the current one's measured.
    fn estimate(&self, i: usize) -> Option<f32> {
        let s = self.situation?;
        let total = self.total.0?;
        let (cur, c) = (self.ladder[self.at], self.ladder[i]);
        let up = self.upscale.0.unwrap_or(0.0);
        let fg = if cur.frame_gen.is_some() { self.framegen.0.unwrap_or(0.0) } else { 0.0 };
        let rest = (total - up - fg).max(0.0);
        let vsr = if self.upscale.0.is_some() { up * vsr_prior(c.level) / vsr_prior(cur.level) } else { 0.0 };
        let fg = match (c.frame_gen, cur.frame_gen, self.framegen.0) {
            (None, _, _) => 0.0,
            (Some(q), Some(was), Some(_)) => fg * fg_prior(q) / fg_prior(was),
            (Some(q), _, _) => fg_prior(q) * (s.multiplier - 1) as f32 * size_scale(s.output),
        };
        Some(rest + vsr + fg)
    }

    /// Takes a playing frame's measurements; true if the choice changed.
    pub fn observe(&mut self, m: Sample, now: f64) -> bool {
        if self.situation.is_none() {
            return false;
        }
        self.budget.add(m.budget);
        self.frames += 1;
        // The first frames after a change are untimed (they show the last choice's times)
        // or loading.
        if self.frames <= SETTLE_FRAMES / 3 {
            return false;
        }
        self.total.add(m.total);
        if let Some(u) = m.upscale {
            self.upscale.add(u);
        }
        if let Some(f) = m.framegen {
            self.framegen.add(f);
        }
        if self.frames < SETTLE_FRAMES {
            return false;
        }
        let (Some(total), Some(budget)) = (self.total.0, self.budget.0) else { return false };
        let to = if total > budget * OVER {
            // Over: the best choice estimated to fit, below this one (or the cheapest).
            let to = (self.at + 1..self.ladder.len())
                .find(|&i| self.estimate(i).is_some_and(|e| e <= budget * FIT))
                .unwrap_or(self.ladder.len() - 1);
            if to != self.at {
                self.ceiling = Some((self.at, now + CEILING));
            }
            to
        } else if now - self.changed >= HOLD_UP {
            // Room to spare: the best choice above this one estimated to fit with room, if
            // it isn't one just given up.
            let floor = match self.ceiling {
                Some((c, until)) if now < until => c + 1,
                _ => 0,
            };
            (floor..self.at).find(|&i| self.estimate(i).is_some_and(|e| e <= budget * ROOM)).unwrap_or(self.at)
        } else {
            self.at
        };
        if to == self.at {
            return false;
        }
        log::info!(
            "auto: {} to {} ({total:.1} of {budget:.1} ms a frame)",
            self.ladder[self.at].label(self.situation.map(|s| s.family)),
            self.ladder[to].label(self.situation.map(|s| s.family))
        );
        self.at = to;
        self.frames = 0;
        self.changed = now;
        self.total = Ema::default();
        self.upscale = Ema::default();
        self.framegen = Ema::default();
        true
    }

    /// For the panel: the choice, and the GPU time against the time there is.
    pub fn summary(&self, vsr: bool) -> Option<String> {
        let c = self.ladder.get(self.at)?;
        let vsr = vsr.then(|| self.situation.map(|s| s.family)).flatten();
        Some(match (self.total.0, self.budget.0) {
            (Some(t), Some(b)) => format!("{} ({t:.1} of {b:.1} ms a frame)", c.label(vsr)),
            _ => c.label(vsr),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UHD: Situation = Situation { family: Family::Standard, multiplier: 2, output: Some((3840, 2160)) };

    /// Plays `secs` at 60 fps, the GPU taking what the 4K estimates say plus `rest` ms.
    fn play(a: &mut Auto, s: Situation, from: f64, secs: f64, rest: f32) -> f64 {
        let mut t = from;
        while t < from + secs {
            let c = a.choose(s, 1000.0 / 60.0, t);
            let up = vsr_prior(c.level);
            let fg = c.frame_gen.map(|q| fg_prior(q) * (s.multiplier - 1) as f32);
            let total = rest + up + fg.unwrap_or(0.0);
            a.observe(Sample { total, upscale: Some(up), framegen: fg, budget: 1000.0 / 60.0 }, t);
            t += 1.0 / 60.0;
        }
        t
    }

    #[test]
    fn settles_on_what_fits() {
        let mut a = Auto::default();
        let t = play(&mut a, UHD, 0.0, 60.0, 1.5);
        // 16.7 ms a frame: at most 15 used, 11.7 to step up. Medium with Medium in-betweens
        // takes 10.7 ms; High with Low ones 16.4, over.
        assert_eq!(
            a.choose(UHD, 1000.0 / 60.0, t),
            Choice { level: Level::Medium, frame_gen: Some(FrameGenQuality::Medium) }
        );
        // And stays there: no swinging up and back.
        let before = a.at;
        let mut changes = 0;
        let mut t = t;
        for _ in 0..120 {
            t = play(&mut a, UHD, t, 1.0, 1.5);
            changes += usize::from(a.at != before);
        }
        assert_eq!(changes, 0);
    }

    #[test]
    fn steps_down_at_once_when_it_gets_dearer() {
        let mut a = Auto::default();
        let t = play(&mut a, UHD, 0.0, 30.0, 1.5);
        let was = a.at;
        // Something else takes the GPU: 6 ms more a frame.
        let t2 = play(&mut a, UHD, t, 1.0, 7.5);
        assert!(a.at > was, "stepped down within a second");
        let _ = t2;
    }

    #[test]
    fn without_frame_generation_only_the_level_changes() {
        let s = Situation { multiplier: 1, ..UHD };
        let mut a = Auto::default();
        let t = play(&mut a, s, 0.0, 30.0, 1.5);
        // High takes 15 ms of the 16.7: too close.
        assert_eq!(a.choose(s, 1000.0 / 60.0, t), Choice { level: Level::Medium, frame_gen: None });
        let small = Situation { output: Some((1920, 1080)), ..s };
        let mut a = Auto::default();
        let t = play(&mut a, small, 0.0, 30.0, 1.0);
        let c = a.choose(small, 1000.0 / 60.0, t);
        assert_eq!(c.frame_gen, None);
    }
}
