//! The master clock. Each audio callback publishes where the media is at a known moment
//! (when the first frame it wrote will be heard) and how fast it moves; readers extrapolate
//! from that with the monotonic clock, and smooth out the callbacks' small timing jitter so
//! the video can follow it every frame.

use std::sync::atomic::{AtomicU64, Ordering, fence};

/// What one callback wrote, in media time. Times are nanoseconds since the output's epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Snapshot {
    /// The `flush` generation it belongs to.
    pub generation: u64,
    /// When the first frame it wrote will be heard.
    pub heard_at: i64,
    /// The media time of that frame.
    pub media: f64,
    /// Media seconds per wall second (the speed, or less over a gap or speed change).
    pub slope: f64,
    /// The media time just after the last frame it wrote: the clock stops there if no more
    /// sound follows (pause, underrun, end).
    pub end: f64,
    /// When the generation's first frame was heard: no clock before then.
    pub first_heard: i64,
    /// That frame's media time. The clock never reads earlier, even if the device's
    /// latency estimate wobbles between callbacks.
    pub first_media: f64,
    /// The previous callback's slope, for the frames still playing before `heard_at`.
    pub prev_slope: f64,
    /// Whether the previous callback's sound runs straight into this one's. If not (after a
    /// pause or underrun), the clock waits at `media` until `heard_at`.
    pub continuous: bool,
}

impl Snapshot {
    /// The media time being heard at `t`, unsmoothed.
    pub fn at(&self, t: i64) -> f64 {
        if t < self.heard_at {
            if self.continuous {
                let back = self.media - self.prev_slope * secs(self.heard_at - t);
                // Not before the first frame, unless the timeline has since jumped back past it.
                if self.media >= self.first_media { back.max(self.first_media) } else { back }
            } else {
                self.media
            }
        } else {
            (self.media + self.slope * secs(t - self.heard_at)).min(self.end)
        }
    }
}

/// One [`Snapshot`], written by the audio thread and read by any, without locks: a
/// sequence lock whose fields are all atomics. There's only ever one writer at a time (the
/// engine's owner).
#[derive(Default)]
pub(crate) struct Cell {
    seq: AtomicU64,
    fields: [AtomicU64; 9],
}

impl Cell {
    pub fn store(&self, s: &Snapshot) {
        let seq = self.seq.load(Ordering::Relaxed);
        self.seq.store(seq + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        let v = [
            s.generation,
            s.heard_at as u64,
            s.media.to_bits(),
            s.slope.to_bits(),
            s.end.to_bits(),
            s.first_heard as u64,
            s.prev_slope.to_bits(),
            s.continuous as u64,
            s.first_media.to_bits(),
        ];
        for (f, v) in self.fields.iter().zip(v) {
            f.store(v, Ordering::Relaxed);
        }
        self.seq.store(seq + 2, Ordering::Release);
    }

    /// The latest snapshot, or `None` before the first.
    pub fn load(&self) -> Option<Snapshot> {
        loop {
            let before = self.seq.load(Ordering::Acquire);
            if before == 0 {
                return None;
            }
            if before % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let v: [u64; 9] = std::array::from_fn(|i| self.fields[i].load(Ordering::Relaxed));
            fence(Ordering::Acquire);
            if self.seq.load(Ordering::Relaxed) == before {
                return Some(Snapshot {
                    generation: v[0],
                    heard_at: v[1] as i64,
                    media: f64::from_bits(v[2]),
                    slope: f64::from_bits(v[3]),
                    end: f64::from_bits(v[4]),
                    first_heard: v[5] as i64,
                    prev_slope: f64::from_bits(v[6]),
                    continuous: v[7] != 0,
                    first_media: f64::from_bits(v[8]),
                });
            }
        }
    }
}

/// A reported time further than this from the latest callback's is a real discontinuity
/// (a seek, a timestamp jump), and it's followed at once rather than smoothed.
const SNAP: f64 = 0.05;
/// How quickly smoothing catches up with the callbacks, in seconds.
const TAU: f64 = 0.1;

/// Turns snapshots into a smooth, monotonic position.
#[derive(Default)]
pub(crate) struct Smoother {
    /// The generation, the time and the value last reported.
    last: Option<(u64, i64, f64)>,
}

impl Smoother {
    pub fn reset(&mut self) {
        self.last = None;
    }

    /// The media time being heard at `now`, given the latest snapshot and the current
    /// generation.
    pub fn position(&mut self, snap: Option<Snapshot>, generation: u64, now: i64) -> Option<f64> {
        let s = match snap {
            Some(s) if s.generation == generation && now >= s.first_heard => s,
            _ => {
                self.last = None;
                return None;
            }
        };
        let now_raw = s.at(now);
        let value = match self.last {
            Some((g, t, prev)) if g == generation => {
                // Judge the latest snapshot by what it says about the last report's moment:
                // a small difference is callback jitter, smoothed away; a big one is real.
                let then_raw = s.at(t);
                let err = then_raw - prev;
                if err.abs() > SNAP {
                    now_raw
                } else {
                    let k = 1.0 - (-secs(now - t).max(0.0) / TAU).exp();
                    // Never step back for jitter: a later frame can't be heard earlier.
                    (prev + (now_raw - then_raw) + err * k).max(prev)
                }
            }
            _ => now_raw,
        };
        self.last = Some((generation, now, value));
        Some(value)
    }
}

pub(crate) fn secs(ns: i64) -> f64 {
    ns as f64 * 1e-9
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = 1_000_000;

    #[test]
    fn cell_round_trips() {
        let c = Cell::default();
        assert!(c.load().is_none());
        let s = Snapshot {
            generation: 3,
            heard_at: -5,
            media: 1.5,
            slope: 2.0,
            end: 1.6,
            first_heard: 7,
            first_media: f64::MIN,
            prev_slope: 1.0,
            continuous: true,
        };
        c.store(&s);
        assert_eq!(c.load(), Some(s));
    }

    /// Callbacks every 10 ms with a few hundred microseconds of jitter and a 30 ms latency
    /// that wobbles by a frame or two: the position must stay within a millisecond of the
    /// truth, never go back, and advance evenly frame to frame.
    #[test]
    fn smooth_and_monotonic_through_jitter() {
        let (speed, latency) = (1.5, 30 * MS);
        let mut rng = 12345u64;
        let mut jitter = move |range: i64| {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 33) as i64 % (2 * range + 1)) - range
        };
        let mut sm = Smoother::default();
        let (mut snap, mut next_cb, mut media_written) = (None, 0i64, 10.0);
        let first_heard = latency;
        let mut last: Option<f64> = None;
        let mut steps = Vec::new();
        // Video frames at 60 Hz for five seconds.
        let mut t = 0;
        while t < 5000 * MS {
            while next_cb <= t {
                // The callback writes 10 ms of output (15 ms of media at 1.5x).
                let lat = latency + jitter(MS / 20);
                let cb = next_cb + jitter(MS / 3);
                snap = Some(Snapshot {
                    generation: 0,
                    heard_at: cb + lat,
                    media: media_written,
                    slope: speed,
                    end: media_written + 0.010 * speed,
                    first_heard,
                    first_media: f64::MIN,
                    prev_slope: speed,
                    continuous: true,
                });
                media_written += 0.010 * speed;
                next_cb += 10 * MS;
            }
            let p = sm.position(snap, 0, t);
            if t < first_heard {
                assert!(p.is_none());
            } else {
                let p = p.unwrap();
                let truth = 10.0 + secs(t - latency) * speed;
                assert!((p - truth).abs() < 0.002, "at {} ms: {p} vs {truth}", t / MS);
                if let Some(l) = last {
                    assert!(p >= l);
                    steps.push(p - l);
                }
                last = Some(p);
            }
            t += 16_666_667;
        }
        // Each frame step is within 0.3 ms of the ideal 25 ms of media.
        let ideal = 0.016_666_667 * speed;
        for s in &steps[10..] {
            assert!((s - ideal).abs() < 0.0003, "step {s}");
        }
    }

    #[test]
    fn holds_at_the_end_and_resumes() {
        let mut sm = Smoother::default();
        let s = Snapshot {
            generation: 0,
            heard_at: 0,
            media: 1.0,
            slope: 1.0,
            end: 1.1,
            first_heard: 0,
            ..Default::default()
        };
        assert_eq!(sm.position(Some(s), 0, 50 * MS), Some(1.05));
        // Nothing more was written: it stops where the sound stops.
        assert!((sm.position(Some(s), 0, 200 * MS).unwrap() - 1.1).abs() < 1e-9);
        assert!((sm.position(Some(s), 0, 400 * MS).unwrap() - 1.1).abs() < 1e-9);
        // Playing again from 500 ms: held until then, then on without a jump.
        let s2 = Snapshot {
            generation: 0,
            heard_at: 500 * MS,
            media: 1.1,
            slope: 1.0,
            end: 1.2,
            first_heard: 0,
            ..Default::default()
        };
        assert!((sm.position(Some(s2), 0, 450 * MS).unwrap() - 1.1).abs() < 1e-9);
        let p = sm.position(Some(s2), 0, 520 * MS).unwrap();
        assert!(p > 1.1 && p < 1.125, "{p}");
    }

    #[test]
    fn none_after_a_flush_and_follows_seeks() {
        let mut sm = Smoother::default();
        let s = Snapshot {
            generation: 0,
            heard_at: 0,
            media: 1.0,
            slope: 1.0,
            end: 9.0,
            first_heard: 0,
            ..Default::default()
        };
        assert!(sm.position(Some(s), 0, MS).is_some());
        // Flushed: generation 1 has nothing heard yet.
        assert!(sm.position(Some(s), 1, 2 * MS).is_none());
        let s1 = Snapshot {
            generation: 1,
            heard_at: 40 * MS,
            media: 100.0,
            slope: 1.0,
            end: 100.5,
            first_heard: 40 * MS,
            first_media: 100.0,
            continuous: true,
            prev_slope: 1.0,
        };
        assert!(sm.position(Some(s1), 1, 30 * MS).is_none());
        assert!((sm.position(Some(s1), 1, 50 * MS).unwrap() - 100.01).abs() < 1e-9);
        // A timestamp jump back within a generation is followed, not held.
        let s2 = Snapshot {
            generation: 1,
            heard_at: 60 * MS,
            media: 50.0,
            slope: 1.0,
            end: 51.0,
            first_heard: 40 * MS,
            first_media: 100.0,
            continuous: true,
            prev_slope: 1.0,
        };
        assert!((sm.position(Some(s2), 1, 70 * MS).unwrap() - 50.01).abs() < 1e-9);
    }

    #[test]
    fn never_before_the_first_frame() {
        // A later callback's latency estimate puts its frames further out than the first
        // one's did; reading back from it mustn't go before where the sound started.
        let s = Snapshot {
            generation: 0,
            heard_at: 200 * MS,
            media: 100.1,
            slope: 1.0,
            end: 100.2,
            first_heard: 40 * MS,
            first_media: 100.0,
            prev_slope: 1.0,
            continuous: true,
        };
        assert_eq!(Smoother::default().position(Some(s), 0, 45 * MS), Some(100.0));
    }
}
