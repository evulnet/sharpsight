//! The performance readouts: frame rate achieved, and time per stage over the last second.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::engine::Stages;

const WINDOW: Duration = Duration::from_secs(1);

/// Mean and 95th percentile of a stage, in milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timing {
    pub mean: f32,
    pub p95: f32,
}

impl Timing {
    fn of(mut v: Vec<f32>) -> Option<Timing> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(f32::total_cmp);
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let i = ((v.len() as f32 * 0.95).ceil() as usize).clamp(1, v.len()) - 1;
        Some(Timing { mean, p95: v[i] })
    }
}

#[derive(Debug, Clone, Default)]
pub struct Summary {
    /// New pictures shown a second.
    pub fps: f32,
    pub decode: Option<Timing>,
    pub upload: Option<Timing>,
    pub deint: Option<Timing>,
    pub shrink: Option<Timing>,
    pub denoise: Option<Timing>,
    pub deblur: Option<Timing>,
    pub skin: Option<Timing>,
    pub steady: Option<Timing>,
    pub convert: Option<Timing>,
    pub restore: Option<Timing>,
    pub upscale: Option<Timing>,
    pub hdr: Option<Timing>,
    pub readback: Option<Timing>,
    pub framegen: Option<Timing>,
    pub display: Option<Timing>,
    /// How long after they were due new pictures were presented.
    pub pacing: Option<Timing>,
    /// All GPU work for a frame.
    pub gpu: Option<Timing>,
}

#[derive(Default)]
pub struct Stats {
    frames: VecDeque<(Instant, Stages)>,
    shown: VecDeque<Instant>,
    display: VecDeque<(Instant, f32)>,
    /// How late new pictures were presented, ms.
    pacing: VecDeque<(Instant, f32)>,
    pub dropped: u64,
    pub late: u64,
    /// The last timings while frames were coming, shown once they stop (paused).
    last: Summary,
}

fn trim<T>(q: &mut VecDeque<(Instant, T)>, now: Instant) {
    while q.front().is_some_and(|(t, _)| now.duration_since(*t) > WINDOW) {
        q.pop_front();
    }
}

impl Stats {
    /// A frame came out of the engine.
    pub fn processed(&mut self, s: Stages) {
        let now = Instant::now();
        self.frames.push_back((now, s));
        trim(&mut self.frames, now);
    }

    /// A new picture went on screen.
    pub fn shown(&mut self) {
        let now = Instant::now();
        self.shown.push_back(now);
        while self.shown.front().is_some_and(|t| now.duration_since(*t) > WINDOW) {
            self.shown.pop_front();
        }
    }

    /// The window took `ms` of CPU to draw and present.
    pub fn displayed(&mut self, ms: f32) {
        let now = Instant::now();
        self.display.push_back((now, ms));
        trim(&mut self.display, now);
    }

    /// A new picture was presented `ms` after it was due.
    pub fn paced(&mut self, ms: f32) {
        let now = Instant::now();
        self.pacing.push_back((now, ms));
        trim(&mut self.pacing, now);
    }

    pub fn reset_counts(&mut self) {
        self.dropped = 0;
        self.late = 0;
    }

    pub fn summary(&mut self) -> Summary {
        let now = Instant::now();
        trim(&mut self.frames, now);
        trim(&mut self.display, now);
        trim(&mut self.pacing, now);
        while self.shown.front().is_some_and(|t| now.duration_since(*t) > WINDOW) {
            self.shown.pop_front();
        }
        let of =
            |f: &dyn Fn(&Stages) -> Option<f32>| Timing::of(self.frames.iter().filter_map(|(_, s)| f(s)).collect());
        // Over the time actually covered (so it's right in the first second too).
        let fps = match (self.shown.front(), self.shown.back()) {
            (Some(a), Some(b)) if self.shown.len() > 1 => {
                let span = b.duration_since(*a).as_secs_f32();
                if span > 0.0 { (self.shown.len() - 1) as f32 / span } else { 0.0 }
            }
            _ => 0.0,
        };
        if self.frames.is_empty() {
            return Summary {
                fps,
                display: Timing::of(self.display.iter().map(|(_, m)| *m).collect()),
                pacing: Timing::of(self.pacing.iter().map(|(_, m)| *m).collect()),
                ..self.last.clone()
            };
        }
        self.last = Summary {
            fps,
            decode: of(&|s| Some(s.decode)),
            upload: of(&|s| s.upload),
            deint: of(&|s| s.deint),
            shrink: of(&|s| s.shrink),
            denoise: of(&|s| s.denoise),
            deblur: of(&|s| s.deblur),
            skin: of(&|s| s.skin),
            steady: of(&|s| s.steady),
            convert: of(&|s| Some(s.convert)),
            restore: of(&|s| s.restore),
            upscale: of(&|s| s.upscale),
            hdr: of(&|s| s.hdr),
            readback: of(&|s| Some(s.readback)),
            framegen: of(&|s| s.framegen),
            display: Timing::of(self.display.iter().map(|(_, m)| *m).collect()),
            pacing: Timing::of(self.pacing.iter().map(|(_, m)| *m).collect()),
            gpu: of(&|s| Some(s.gpu_total())),
        };
        self.last.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles() {
        let t = Timing::of((1..=100).map(|i| i as f32).collect()).unwrap();
        assert_eq!(t.mean, 50.5);
        assert_eq!(t.p95, 95.0);
        assert_eq!(Timing::of(vec![3.0]).unwrap(), Timing { mean: 3.0, p95: 3.0 });
        assert!(Timing::of(vec![]).is_none());
    }
}
