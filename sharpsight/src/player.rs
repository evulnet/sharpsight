//! When each picture is shown: the playback clock, the queue of pictures the engine has
//! made ahead, and the counts of frames dropped (made, but due after a later one was) and
//! late (shown after they were due because the engine hadn't made them yet).

use std::collections::VecDeque;
use std::time::Instant;

use crate::engine::Output;

/// The playback position, running from a moment it was set.
#[derive(Debug, Clone, Copy)]
pub struct Clock {
    anchor: Instant,
    pts: f64,
    pub speed: f64,
    pub running: bool,
}

impl Clock {
    pub fn new() -> Self {
        Self { anchor: Instant::now(), pts: 0.0, speed: 1.0, running: false }
    }

    pub fn now(&self) -> f64 {
        self.at(Instant::now())
    }

    pub fn at(&self, t: Instant) -> f64 {
        if self.running {
            self.pts + t.saturating_duration_since(self.anchor).as_secs_f64() * self.speed
        } else {
            self.pts
        }
    }

    pub fn set(&mut self, pts: f64) {
        self.anchor = Instant::now();
        self.pts = pts;
    }

    pub fn run(&mut self, running: bool) {
        let pts = self.now();
        self.running = running;
        self.set(pts);
    }

    pub fn set_speed(&mut self, speed: f64) {
        let pts = self.now();
        self.speed = speed;
        self.set(pts);
    }
}

/// How far (seconds of video) the clock can run past the end, and past the last frame
/// shown, before playback counts as over without the end having been reached.
const PAST_END: f64 = 0.5;
/// How long without a frame from the engine (that hasn't said it's ended) before it's taken
/// to have nothing more.
const QUIET: std::time::Duration = std::time::Duration::from_secs(2);

pub struct Player {
    pub clock: Clock,
    pub playing: bool,
    /// Frames from before this are stale (from before a seek).
    pub serial: u64,
    /// The next frame of this serial is shown at once (after a seek or refresh).
    awaiting: bool,
    queue: VecDeque<Output>,
    pub current: Option<Output>,
    /// The video's frame duration, to judge lateness.
    pub frame_time: f64,
    pub ended: bool,
    /// Just resumed: frames skipped to catch up with the sound (which played out its
    /// device's buffer after the picture paused) aren't counted as dropped.
    pub resumed: bool,
    /// Frames to step on to while paused, as they come.
    pub steps: u32,
    /// Stepped since playing: the sound's no longer where the picture is.
    pub stepped: bool,
    /// When the engine last sent a frame (of any serial).
    received: Instant,
    /// How far behind (seconds of video) playback may fall before a frame's dropped to
    /// catch up: half a refresh at a fixed refresh rate, so a draw a little early or late
    /// doesn't drop one frame and repeat the next (when the video's frames fall near the
    /// draws, as 60 fps at 60 Hz may, a millisecond either way would). With variable
    /// refresh, which draws as each frame's due: 0.
    pub slack: f64,
}

/// What the player wants done after looking at the queue.
#[derive(Default)]
pub struct Tick {
    /// A new picture to put on screen.
    pub show: bool,
    /// Slots to give back to the engine.
    pub done: Vec<Output>,
    pub dropped: u64,
    pub late: u64,
}

impl Player {
    pub fn new(fps: f64) -> Self {
        Self {
            clock: Clock::new(),
            playing: false,
            serial: 0,
            awaiting: true,
            queue: VecDeque::new(),
            current: None,
            frame_time: 1.0 / if fps > 0.0 { fps } else { 25.0 },
            ended: false,
            resumed: false,
            steps: 0,
            stepped: false,
            received: Instant::now(),
            slack: 0.0,
        }
    }

    /// Starts a new serial (a seek or refresh): the queue is stale. Returns its slots.
    pub fn restart(&mut self) -> (u64, Vec<Output>) {
        self.serial += 1;
        self.awaiting = true;
        self.ended = false;
        self.steps = 0;
        (self.serial, self.queue.drain(..).collect())
    }

    /// Takes a frame from the engine; a stale one is returned at once.
    pub fn push(&mut self, out: Output) -> Option<Output> {
        self.received = Instant::now();
        if out.serial != self.serial {
            return Some(out);
        }
        self.queue.push_back(out);
        None
    }

    pub fn end(&mut self, serial: u64) {
        if serial == self.serial {
            self.ended = true;
        }
    }

    /// Waiting for the first frame after opening, a seek or a refresh.
    pub fn awaiting(&self) -> bool {
        self.awaiting
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// Whether playback reached the end: nothing more coming and the last frame shown (or,
    /// after a seek that found none, none coming).
    pub fn finished(&self) -> bool {
        self.ended && self.queue.is_empty()
    }

    /// Its state in a line, for the log when playback seems stuck.
    pub fn describe(&self) -> String {
        format!(
            "playing {} awaiting {} ended {} clock {:.3} (speed {}, running {}) shown {:?} queued {} (first {:?}, last {:?})",
            self.playing,
            self.awaiting,
            self.ended,
            self.clock.now(),
            self.clock.speed,
            self.clock.running,
            self.current.as_ref().map(|f| f.pts),
            self.queue.len(),
            self.queue.front().map(|f| (f.pts, f.hidden, f.generated)),
            self.queue.back().map(|f| f.pts),
        )
    }

    /// Whether playback's over: finished, or the clock's well past the end with nothing
    /// more to show (a frame stamped long after the rest, or an end that never came), so
    /// it doesn't sit at the end playing.
    pub fn over(&self, duration: Option<f64>) -> bool {
        if self.finished() {
            return true;
        }
        let Some(d) = duration.filter(|d| d.is_finite() && *d > 0.0) else { return false };
        let shown = self.current.as_ref().map_or(0.0, |f| f.pts);
        // An engine that's behind is still sending: only one that's ended, or gone quiet,
        // has nothing more.
        let quiet = self.queue.is_empty() && self.received.elapsed() > QUIET;
        let nothing_more = self.ended || quiet;
        self.playing && !self.awaiting && nothing_more && self.clock.now() > d.max(shown) + PAST_END
    }

    /// Picks what to show now.
    pub fn tick(&mut self) -> Tick {
        let mut t = Tick::default();
        if self.awaiting {
            if let Some(first) = self.queue.pop_front() {
                self.awaiting = false;
                self.clock.set(first.pts);
                self.replace(first, &mut t);
            }
            return t;
        }
        if !self.playing {
            if self.steps > 0
                && let Some(f) = self.queue.pop_front()
            {
                self.steps -= 1;
                self.clock.set(f.pts);
                self.replace(f, &mut t);
            }
            return t;
        }
        let now = self.clock.now();
        // A frame held up by the chain being built (opening, resizing, changing settings):
        // playback carries on from it, rather than dropping its way back to the clock.
        if let Some(f) = self.queue.pop_front_if(|f| f.info.rebuilt && f.pts <= now + 0.002) {
            self.clock.set(f.pts);
            self.replace(f, &mut t);
            return t;
        }
        // The latest frame that's due; any due before it are dropped. Frames off frame
        // generation's grid are passed over (not dropped: the in-betweens stand for them).
        let mut pick: Option<Output> = None;
        while self.queue.front().is_some_and(|f| f.pts <= now + 0.002 && !(f.info.rebuilt && pick.is_some())) {
            let f = self.queue.pop_front().expect("checked");
            if f.hidden && !f.info.rebuilt {
                t.done.push(f);
                continue;
            }
            if let Some(old) = &pick {
                // Two due: the earlier's dropped only when the later's well overdue too
                // (playback's behind); else the later waits for the next draw.
                if self.slack > 0.0 && f.pts > now - self.slack {
                    self.queue.push_front(f);
                    break;
                }
                log::trace!("dropping {:.4} for a later one, at {now:.4}", old.pts);
            }
            if let Some(old) = pick.replace(f) {
                t.dropped += 1;
                t.done.push(old);
            }
        }
        if let Some(f) = pick {
            // Shown more than a frame after it was due: the engine was behind.
            if now - f.pts > self.frame_time * 1.5 && !self.resumed {
                t.late += 1;
            }
            self.replace(f, &mut t);
        }
        if std::mem::take(&mut self.resumed) {
            t.dropped = 0;
        }
        t
    }

    /// Puts `f` on screen. The window gives the slot back once it's uploaded, so the one
    /// replaced has none left to return.
    fn replace(&mut self, f: Output, t: &mut Tick) {
        self.current = Some(f);
        t.show = true;
    }

    /// When the next queued frame is due, if one is.
    pub fn next_due(&self) -> Option<Instant> {
        let f = self.queue.front()?;
        let wait = (f.pts - self.clock.now()) / self.clock.speed.max(0.01);
        Some(Instant::now() + std::time::Duration::from_secs_f64(wait.max(0.0)))
    }

    /// The position shown: the current frame's time.
    pub fn position(&self) -> f64 {
        self.current.as_ref().map_or(self.clock.now(), |f| f.pts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seek past the last frame: the engine finds none and ends. That's the end, not a
    /// wait for a frame that never comes.
    #[test]
    fn ends_after_a_seek_that_found_nothing() {
        let mut p = Player::new(30.0);
        p.playing = true;
        let (serial, _) = p.restart();
        assert!(!p.finished());
        p.end(serial - 1);
        assert!(!p.finished(), "an end from before the seek isn't this one's");
        p.end(serial);
        assert!(p.finished());
    }

    /// Nothing comes after the last frame (an end never reported, or a last frame stamped
    /// far later than the rest): once the clock's well past the end, it's over.
    #[test]
    fn over_once_well_past_the_end() {
        let mut p = Player::new(30.0);
        p.playing = true;
        p.awaiting = false;
        p.clock.set(10.2);
        assert!(!p.over(Some(10.0)), "just past the end: the last frames may yet come");
        assert!(!p.over(None), "without a duration there's no telling");
        p.clock.set(10.6);
        assert!(!p.over(Some(10.0)), "the engine may be behind, still sending");
        p.received -= QUIET * 2;
        assert!(p.over(Some(10.0)), "gone quiet");
        p.playing = false;
        assert!(!p.over(Some(10.0)), "paused isn't over");
        p.playing = true;
        p.received = Instant::now();
        p.ended = true;
        assert!(p.over(Some(10.0)), "ended");
    }

    fn output(pts: f64) -> Output {
        Output {
            pts,
            serial: 0,
            refresh: false,
            slot: Default::default(),
            info: crate::engine::FrameInfo {
                stages: Default::default(),
                skipped: 0,
                source_size: (0, 0),
                region: None,
                output_size: (0, 0),
                path: crate::source::DecodePath::Gpu,
                format: String::new(),
                fields: None,
                rate: None,
                colour: String::new(),
                precision: String::new(),
                measured_peak: None,
                hdr_out: false,
                hdr_source: false,
                hdr_error: None,
                chain: String::new(),
                vsr_error: None,
                rebuilt: false,
                enhanced: false,
                bars: None,
                steady: None,
                shown_rate: None,
                framegen: None,
                auto: None,
            },
            generated: false,
            hidden: false,
        }
    }

    /// 60 fps on a 60 Hz display, its frames `phase` after the draws, each draw up to
    /// 1.5 ms early or late, and running `behind_by` late by the end (as a slow GPU would).
    fn drops(slack: f64, behind_by: f64, phase: f64) -> u64 {
        let mut p = Player::new(60.0);
        p.playing = true;
        p.awaiting = false;
        p.slack = slack;
        p.clock.running = false;
        let refresh = 1.0 / 60.0;
        let mut dropped = 0;
        let mut seed = 12345u32;
        for i in 0..600 {
            p.queue.push_back(output(i as f64 / 60.0 + phase));
        }
        for k in 1..590 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let jitter = ((seed >> 8) as f64 / (1u64 << 24) as f64 - 0.5) * 0.003;
            p.clock.set(k as f64 * refresh + jitter + behind_by * k as f64 / 590.0);
            dropped += p.tick().dropped;
        }
        dropped
    }

    /// Wherever the frames fall between the draws: with no slack, those due near a draw
    /// (2 ms after, where frames are taken early up to) drop and repeat frames; with half
    /// a refresh's, none drop.
    #[test]
    fn a_draw_a_little_off_doesnt_drop_frames() {
        let half = 1.0 / 120.0;
        assert!(drops(0.0, 0.0, 0.002) > 50, "{}", drops(0.0, 0.0, 0.002));
        for i in 0..17 {
            let phase = i as f64 / 1000.0;
            assert_eq!(drops(half, 0.0, phase), 0, "phase {phase}");
        }
    }

    #[test]
    fn falling_behind_still_drops_to_catch_up() {
        // Ten frames behind by the end: dropped, not shown ever later.
        for i in 0..17 {
            let n = drops(1.0 / 120.0, 10.0 / 60.0, i as f64 / 1000.0);
            assert!((8..=11).contains(&n), "{n}");
        }
    }
}
