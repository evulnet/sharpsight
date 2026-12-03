//! Changing speed without changing pitch, with Signalsmith Stretch (vendored C++, MIT; built
//! by `build.rs`). It's a phase vocoder with phase locking, which holds up much better than
//! WSOLA on music and keeps speech intelligible from 0.25x to 4x (it goes on
//! working down to 0.1x, smeared).
//!
//! The library's timing model, which the clock relies on: it has a *processing time* that
//! moves through the input at the speed given by the ratio of input to output frames handed
//! to each `process`. Input is consumed [`Stretcher::input_latency`] frames ahead of the
//! processing time, and the output for a processing time comes out
//! [`Stretcher::output_latency`] output frames after it.

use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{Result, bail};

unsafe extern "C" {
    fn ss_stretch_new(channels: i32, rate: f32, seed: i64) -> *mut c_void;
    fn ss_stretch_free(h: *mut c_void);
    fn ss_stretch_reset(h: *mut c_void);
    fn ss_stretch_input_latency(h: *const c_void) -> i32;
    fn ss_stretch_output_latency(h: *const c_void) -> i32;
    fn ss_stretch_block(h: *const c_void) -> i32;
    fn ss_stretch_interval(h: *const c_void) -> i32;
    fn ss_stretch_seek(h: *mut c_void, input: *const f32, frames: i32, rate: f64) -> i32;
    fn ss_stretch_process(h: *mut c_void, input: *const f32, in_frames: i32, output: *mut f32, out_frames: i32) -> i32;
}

/// A time-stretcher for interleaved f32 audio.
pub(crate) struct Stretcher {
    handle: NonNull<c_void>,
    channels: usize,
}

// SAFETY: the C++ object is plain data with no thread affinity; `&mut self` serialises use.
unsafe impl Send for Stretcher {}

impl Stretcher {
    /// Configured with the library's default preset (120 ms blocks, 30 ms hops).
    pub fn new(channels: usize, rate: u32) -> Result<Self> {
        if channels == 0 || channels > 64 {
            bail!("can't time-stretch {channels} channels");
        }
        // A fixed seed: the result is the same every run, which keeps tests repeatable.
        // SAFETY: plain arguments; null on failure.
        let p = unsafe { ss_stretch_new(channels as i32, rate as f32, 0x5eed) };
        let Some(handle) = NonNull::new(p) else { bail!("couldn't create the time-stretcher") };
        Ok(Self { handle, channels })
    }

    /// Input frames consumed ahead of the processing time.
    pub fn input_latency(&self) -> usize {
        // SAFETY: a live handle.
        unsafe { ss_stretch_input_latency(self.handle.as_ptr()) }.max(0) as usize
    }

    /// Output frames between the processing time and the output for it.
    pub fn output_latency(&self) -> usize {
        // SAFETY: a live handle.
        unsafe { ss_stretch_output_latency(self.handle.as_ptr()) }.max(0) as usize
    }

    /// How much input `seek` wants for a clean start: one block plus one hop.
    pub fn preroll(&self) -> usize {
        // SAFETY: a live handle.
        let (block, interval) =
            unsafe { (ss_stretch_block(self.handle.as_ptr()), ss_stretch_interval(self.handle.as_ptr())) };
        (block + interval).max(0) as usize
    }

    pub fn reset(&mut self) {
        // SAFETY: a live handle.
        unsafe { ss_stretch_reset(self.handle.as_ptr()) }
    }

    /// Primes it with the input just before a new start, so the processing time becomes
    /// `input_latency()` frames before the end of `input`.
    pub fn seek(&mut self, input: &[f32], speed: f64) {
        debug_assert_eq!(input.len() % self.channels, 0);
        let frames = (input.len() / self.channels) as i32;
        // SAFETY: `input` holds `frames` interleaved frames of `channels`.
        let r = unsafe { ss_stretch_seek(self.handle.as_ptr(), input.as_ptr(), frames, speed) };
        debug_assert_eq!(r, 0);
    }

    /// Stretches `input` into exactly `output`: the speed is the ratio of their lengths.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len() % self.channels, 0);
        debug_assert_eq!(output.len() % self.channels, 0);
        let (n_in, n_out) = ((input.len() / self.channels) as i32, (output.len() / self.channels) as i32);
        // SAFETY: both buffers hold the stated number of interleaved frames.
        let r = unsafe { ss_stretch_process(self.handle.as_ptr(), input.as_ptr(), n_in, output.as_mut_ptr(), n_out) };
        if r != 0 {
            // Only a failed allocation could get here; silence beats garbage.
            output.fill(0.0);
        }
    }
}

impl Drop for Stretcher {
    fn drop(&mut self) {
        // SAFETY: created by `ss_stretch_new`, freed once.
        unsafe { ss_stretch_free(self.handle.as_ptr()) }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn sine(freq: f64, rate: u32, channels: usize, frames: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let s = (0.5 * (std::f64::consts::TAU * freq * i as f64 / rate as f64).sin()) as f32;
            v.extend(std::iter::repeat_n(s, channels));
        }
        v
    }

    /// The frequency of channel `c`, from upward zero crossings (interpolated).
    pub fn frequency(buf: &[f32], channels: usize, c: usize, rate: u32) -> f64 {
        let x: Vec<f32> = buf.iter().skip(c).step_by(channels).copied().collect();
        let mut crossings = Vec::new();
        for i in 1..x.len() {
            if x[i - 1] < 0.0 && x[i] >= 0.0 {
                crossings.push(i as f64 - 1.0 + (-x[i - 1] / (x[i] - x[i - 1])) as f64);
            }
        }
        assert!(crossings.len() > 10, "too few zero crossings");
        let span = crossings.last().unwrap() - crossings[0];
        (crossings.len() - 1) as f64 * rate as f64 / span
    }

    /// Stretches in uneven chunks, as the audio callback would.
    fn stretch_all(input: &[f32], channels: usize, rate: u32, speed: f64) -> Vec<f32> {
        let mut s = Stretcher::new(channels, rate).unwrap();
        let frames_in = input.len() / channels;
        let mut out = Vec::new();
        let (mut pos, mut frac) = (0usize, 0.0);
        for chunk in [480usize, 512, 441, 1024, 256].iter().cycle() {
            let want = frac + *chunk as f64 * speed;
            let n_in = want.floor() as usize;
            frac = want - n_in as f64;
            if pos + n_in > frames_in {
                break;
            }
            let mut o = vec![0.0; chunk * channels];
            s.process(&input[pos * channels..(pos + n_in) * channels], &mut o);
            pos += n_in;
            out.extend_from_slice(&o);
        }
        out
    }

    #[test]
    fn keeps_pitch_and_changes_length() {
        let (rate, channels) = (48_000, 2);
        let input = sine(440.0, rate, channels, rate as usize * 4);
        for speed in [0.5, 0.75, 1.5, 2.0, 4.0] {
            let out = stretch_all(&input, channels, rate, speed);
            let expected = input.len() as f64 / speed;
            let ratio = out.len() as f64 / expected;
            assert!((0.97..=1.0).contains(&ratio), "speed {speed}: length ratio {ratio}");
            // Skip the start-up (latency and ramp) and measure the rest.
            let skip = (rate as usize / 4) * channels;
            for c in 0..channels {
                let f = frequency(&out[skip..], channels, c, rate);
                assert!((f - 440.0).abs() < 2.0, "speed {speed}: {f} Hz");
            }
            let peak = out[skip..].iter().fold(0f32, |m, s| m.max(s.abs()));
            assert!((0.35..0.7).contains(&peak), "speed {speed}: level {peak}");
        }
    }

    #[test]
    fn latencies_are_sane() {
        let s = Stretcher::new(2, 48_000).unwrap();
        let (i, o) = (s.input_latency(), s.output_latency());
        // About half a 120 ms block each.
        assert!((1000..6000).contains(&i) && (1000..6000).contains(&o), "{i} {o}");
        assert!(s.preroll() > i);
    }
}
