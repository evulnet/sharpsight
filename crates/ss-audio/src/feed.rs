//! The decoder's side of the queue. Pushed samples are placed on the media timeline: a gap
//! in the timestamps becomes silence, an overlap is trimmed, and a jump too big for either
//! starts the timeline afresh. Only the starts of timelines travel with the samples (as
//! [`Marker`]s); between them every frame is 1/rate seconds after the one before.

use rtrb::{Consumer, Producer, RingBuffer};

/// Timestamps this close to where the last push ended are taken as contiguous. It's well
/// above container rounding (a millisecond or so) but small enough not to be heard.
pub(crate) const TOLERANCE: f64 = 0.03;
/// Gaps up to this long are filled with silence, so the clock runs on through them as the
/// video does; bigger jumps (a timestamp reset) restart the timeline instead.
pub(crate) const MAX_GAP: f64 = 10.0;
/// Overlaps up to this long are trimmed; a bigger step back restarts the timeline.
pub(crate) const MAX_BACK: f64 = 1.0;

/// The media time of a frame in the queue, from which the frames after it are timed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Marker {
    /// The `flush` generation it belongs to.
    pub generation: u64,
    /// Its index among all frames ever queued.
    pub at: u64,
    pub pts: f64,
}

/// What to do with a push.
#[derive(Debug, PartialEq)]
pub(crate) enum Place {
    /// Start a new timeline at its timestamp.
    Anchor,
    /// Carry on after `silence` frames of silence, dropping its first `skip` frames.
    Continue { silence: usize, skip: usize },
}

/// Where `frames` frames stamped `pts` go, when the timeline expects `next` next.
pub(crate) fn place(next: Option<f64>, pts: f64, frames: usize, rate: f64) -> Place {
    let Some(next) = next else { return Place::Anchor };
    let diff = pts - next;
    if !diff.is_finite() {
        Place::Anchor
    } else if diff.abs() <= TOLERANCE {
        Place::Continue { silence: 0, skip: 0 }
    } else if diff > 0.0 {
        if diff <= MAX_GAP {
            Place::Continue { silence: (diff * rate).round() as usize, skip: 0 }
        } else {
            Place::Anchor
        }
    } else if -diff <= MAX_BACK {
        Place::Continue { silence: 0, skip: ((-diff * rate).round() as usize).min(frames) }
    } else {
        Place::Anchor
    }
}

/// The producer ends of the queue, and the timeline so far.
pub(crate) struct Feeder {
    samples: Producer<f32>,
    markers: Producer<Marker>,
    channels: usize,
    rate: f64,
    /// Frames ever written.
    pub written: u64,
    /// The current timeline's marker.
    anchor: Option<Marker>,
    pub generation: u64,
}

/// Room for this many markers in flight: one per timestamp jump.
const MARKERS: usize = 1024;

impl Feeder {
    /// A queue holding up to `capacity` frames, and its consumer ends.
    pub fn new(channels: usize, rate: u32, capacity: usize) -> (Self, Consumer<f32>, Consumer<Marker>) {
        let (samples, sc) = RingBuffer::new(capacity * channels);
        let (markers, mc) = RingBuffer::new(MARKERS);
        let feeder = Self { samples, markers, channels, rate: rate as f64, written: 0, anchor: None, generation: 0 };
        (feeder, sc, mc)
    }

    /// The media time the next frame should have, if a timeline has started.
    pub fn next(&self) -> Option<f64> {
        self.anchor.map(|a| a.pts + (self.written - a.at) as f64 / self.rate)
    }

    /// Frames queued and not yet taken by the output.
    pub fn queued(&self) -> usize {
        (self.samples.buffer().capacity() - self.samples.slots()) / self.channels
    }

    /// Starts a new timeline at the next frame. False if the marker queue is full.
    pub fn anchor(&mut self, pts: f64) -> bool {
        let m = Marker { generation: self.generation, at: self.written, pts };
        if self.markers.push(m).is_err() {
            return false;
        }
        self.anchor = Some(m);
        true
    }

    /// Forgets the timeline, for a flush.
    pub fn restart(&mut self, generation: u64) {
        self.generation = generation;
        self.anchor = None;
    }

    /// Queues up to `limit` frames in all: `silence` frames of silence first, then frames
    /// from `data`. Returns how many of each were taken.
    pub fn write(&mut self, limit: usize, silence: usize, data: &[f32]) -> (usize, usize) {
        let room = limit.saturating_sub(self.queued()).min(self.samples.slots() / self.channels);
        let quiet = silence.min(room);
        let frames = (data.len() / self.channels).min(room - quiet);
        let n = (quiet + frames) * self.channels;
        if n == 0 {
            return (0, 0);
        }
        let Ok(mut chunk) = self.samples.write_chunk(n) else { return (0, 0) };
        let (a, b) = chunk.as_mut_slices();
        let src = std::iter::repeat_n(0.0, quiet * self.channels).chain(data[..frames * self.channels].iter().copied());
        for (d, s) in a.iter_mut().chain(b.iter_mut()).zip(src) {
            *d = s;
        }
        chunk.commit_all();
        self.written += (quiet + frames) as u64;
        (quiet, frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_pushes_on_the_timeline() {
        let r = 48_000.0;
        assert_eq!(place(None, 5.0, 100, r), Place::Anchor);
        assert_eq!(place(Some(1.0), 1.01, 100, r), Place::Continue { silence: 0, skip: 0 });
        assert_eq!(place(Some(1.0), 0.99, 100, r), Place::Continue { silence: 0, skip: 0 });
        // A half-second gap becomes half a second of silence.
        assert_eq!(place(Some(1.0), 1.5, 100, r), Place::Continue { silence: 24_000, skip: 0 });
        // A 50 ms overlap trims 2400 frames; one longer than the push drops it all.
        assert_eq!(place(Some(1.0), 0.95, 10_000, r), Place::Continue { silence: 0, skip: 2400 });
        assert_eq!(place(Some(1.0), 0.95, 1000, r), Place::Continue { silence: 0, skip: 1000 });
        // Jumps too big either way restart the timeline.
        assert_eq!(place(Some(1.0), 20.0, 100, r), Place::Anchor);
        assert_eq!(place(Some(10.0), 2.0, 100, r), Place::Anchor);
        assert_eq!(place(Some(1.0), f64::NAN, 100, r), Place::Anchor);
    }

    #[test]
    fn writes_silence_then_data_up_to_the_limit() {
        let (mut f, mut c, mut m) = Feeder::new(2, 48_000, 1000);
        assert!(f.anchor(3.0));
        assert_eq!(m.pop().unwrap(), Marker { generation: 0, at: 0, pts: 3.0 });
        let data = [1.0f32; 2 * 300];
        assert_eq!(f.write(400, 200, &data), (200, 200));
        assert_eq!(f.queued(), 400);
        assert_eq!(f.write(400, 0, &data), (0, 0));
        assert!((f.next().unwrap() - (3.0 + 400.0 / 48_000.0)).abs() < 1e-12);
        let chunk = c.read_chunk(800).unwrap();
        let (a, b) = chunk.as_slices();
        let all: Vec<f32> = a.iter().chain(b).copied().collect();
        assert!(all[..400].iter().all(|&s| s == 0.0) && all[400..].iter().all(|&s| s == 1.0));
        chunk.commit_all();
        assert_eq!(f.queued(), 0);
    }
}
