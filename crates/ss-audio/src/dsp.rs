//! Volume, night mode and the limiter, applied to interleaved frames on the audio thread.
//! Nothing here allocates.

/// Volume changes glide over about this long, so a slider doesn't zipper or click.
const GLIDE_SECS: f32 = 0.005;

/// Night mode: a gentle feed-forward compressor across all channels together (so the
/// stereo image doesn't wander), with make-up gain to lift dialogue.
const NIGHT_THRESHOLD_DB: f32 = -30.0;
const NIGHT_RATIO: f32 = 3.0;
const NIGHT_KNEE_DB: f32 = 10.0;
const NIGHT_MAKEUP_DB: f32 = 9.0;
const NIGHT_ATTACK_SECS: f32 = 0.010;
const NIGHT_RELEASE_SECS: f32 = 0.250;

/// The limiter holds peaks to this, and a soft clipper above `KNEE` catches what its 1 ms
/// attack lets through. Together they stay below full scale without harsh clipping.
const CEILING: f32 = 0.89; // -1 dBFS
const KNEE: f32 = 0.9;
/// Where the soft clipper levels off: just short of full scale, so even an f32 rounding
/// can't reach it.
const CLIP_MAX: f32 = 0.99;
const LIMIT_ATTACK_SECS: f32 = 0.001;
const LIMIT_RELEASE_SECS: f32 = 0.100;

pub(crate) struct Dsp {
    channels: usize,
    gain: f32,
    glide: f32,
    /// Night mode's level detector, in dB.
    level_db: f32,
    night_attack: f32,
    night_release: f32,
    /// The limiter's peak envelope.
    peak: f32,
    limit_attack: f32,
    limit_release: f32,
}

/// The per-sample smoothing coefficient for a time constant.
fn coef(secs: f32, rate: f32) -> f32 {
    1.0 - (-1.0 / (secs * rate)).exp()
}

impl Dsp {
    pub fn new(channels: usize, rate: u32, gain: f32) -> Self {
        let r = rate as f32;
        Self {
            channels,
            gain,
            glide: coef(GLIDE_SECS, r),
            level_db: -120.0,
            night_attack: coef(NIGHT_ATTACK_SECS, r),
            night_release: coef(NIGHT_RELEASE_SECS, r),
            peak: 0.0,
            limit_attack: coef(LIMIT_ATTACK_SECS, r),
            limit_release: coef(LIMIT_RELEASE_SECS, r),
        }
    }

    /// Applies `target` gain (gliding to it), night mode if `night`, and the limiter
    /// whenever the gain or night mode could push peaks over full scale. At unity gain
    /// with night mode off, the samples pass through untouched.
    pub fn process(&mut self, buf: &mut [f32], target: f32, night: bool) {
        if !night && self.gain == target && target == 1.0 {
            self.peak = 0.0;
            return;
        }
        for frame in buf.chunks_exact_mut(self.channels) {
            self.gain += (target - self.gain) * self.glide;
            if (self.gain - target).abs() < 1e-5 {
                self.gain = target;
            }
            let mut g = self.gain;
            if night {
                g *= self.compress(frame.iter().fold(0f32, |m, s| m.max(s.abs())));
            }
            if g > 1.0 || night {
                let peak = frame.iter().fold(0f32, |m, s| m.max(s.abs())) * g;
                let c = if peak > self.peak { self.limit_attack } else { self.limit_release };
                self.peak += (peak - self.peak) * c;
                if self.peak > CEILING {
                    g *= CEILING / self.peak;
                }
                for s in frame.iter_mut() {
                    *s = soft_clip(*s * g);
                }
            } else {
                self.peak = 0.0;
                for s in frame.iter_mut() {
                    *s *= g;
                }
            }
        }
    }

    /// Night mode's gain for a frame whose loudest sample is `peak`.
    fn compress(&mut self, peak: f32) -> f32 {
        let db = 20.0 * peak.max(1e-6).log10();
        let c = if db > self.level_db { self.night_attack } else { self.night_release };
        self.level_db += (db - self.level_db) * c;
        let over = self.level_db - NIGHT_THRESHOLD_DB;
        let slope = 1.0 - 1.0 / NIGHT_RATIO;
        let reduce = if over <= -NIGHT_KNEE_DB / 2.0 {
            0.0
        } else if over >= NIGHT_KNEE_DB / 2.0 {
            over * slope
        } else {
            let x = over + NIGHT_KNEE_DB / 2.0;
            x * x / (2.0 * NIGHT_KNEE_DB) * slope
        };
        10f32.powf((NIGHT_MAKEUP_DB - reduce) / 20.0)
    }
}

/// Linear up to `KNEE`, then bending smoothly towards (never past) `CLIP_MAX`.
fn soft_clip(x: f32) -> f32 {
    let a = x.abs();
    if a <= KNEE {
        x
    } else {
        let room = CLIP_MAX - KNEE;
        (KNEE + room * ((a - KNEE) / room).tanh()).copysign(x)
    }
}

/// The amplitude for a volume setting: squared, so equal slider steps sound about even.
/// 1.0 is unity and 2.0 is four times (+12 dB).
pub(crate) fn volume_gain(volume: f32) -> f32 {
    let v = volume.clamp(0.0, 2.0);
    v * v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(level: f32, frames: usize, channels: usize) -> Vec<f32> {
        (0..frames * channels)
            .map(|i| level * (std::f32::consts::TAU * 1000.0 * (i / channels) as f32 / 48_000.0).sin())
            .collect()
    }

    fn peak(buf: &[f32]) -> f32 {
        buf.iter().fold(0f32, |m, s| m.max(s.abs()))
    }

    #[test]
    fn unity_passes_through_untouched() {
        let mut d = Dsp::new(2, 48_000, 1.0);
        let orig = tone(1.0, 4800, 2);
        let mut buf = orig.clone();
        d.process(&mut buf, 1.0, false);
        assert_eq!(buf, orig);
    }

    #[test]
    fn boost_is_limited_below_full_scale() {
        let mut d = Dsp::new(2, 48_000, 4.0);
        let mut buf = tone(1.0, 48_000, 2);
        d.process(&mut buf, 4.0, false);
        assert!(peak(&buf) < 1.0);
        // Once settled the limiter holds it near the ceiling, not squashed far below.
        let settled = peak(&buf[2 * 24_000..]);
        assert!((0.8..1.0).contains(&settled), "{settled}");
        // A quiet passage is boosted the full 4x.
        let mut quiet = tone(0.05, 48_000, 2);
        let mut d = Dsp::new(2, 48_000, 4.0);
        d.process(&mut quiet, 4.0, false);
        assert!((peak(&quiet[2 * 24_000..]) - 0.2).abs() < 0.01);
    }

    #[test]
    fn volume_glides_and_mutes() {
        let mut d = Dsp::new(1, 48_000, 1.0);
        let mut buf = vec![0.5; 4800];
        d.process(&mut buf, 0.0, false);
        // No click: the first sample is barely changed, the end is silent.
        assert!(buf[0] > 0.49 && buf[4799].abs() < 1e-6);
        assert!(buf.windows(2).all(|w| w[1] <= w[0]));
    }

    #[test]
    fn night_mode_narrows_the_range() {
        let level = |l: f32| {
            let mut d = Dsp::new(2, 48_000, 1.0);
            let mut buf = tone(l, 48_000, 2);
            d.process(&mut buf, 1.0, true);
            peak(&buf[2 * 24_000..])
        };
        let (loud, quiet) = (level(0.9), level(0.01));
        // 39 dB apart going in; much less coming out, and the quiet one is louder than it was.
        let out_range = 20.0 * (loud / quiet).log10();
        assert!(out_range < 25.0, "{out_range} dB");
        assert!(quiet > 0.02 && loud < 1.0);
    }

    #[test]
    fn soft_clip_is_continuous_and_bounded() {
        assert_eq!(soft_clip(0.5), 0.5);
        assert!((soft_clip(KNEE + 1e-4) - KNEE).abs() < 2e-4);
        assert!(soft_clip(10.0) <= 1.0 && soft_clip(-10.0) >= -1.0);
    }
}
