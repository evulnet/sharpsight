//! A watchdog for the diagnostic log: the window's thread and the engine's say what they're
//! doing as they go (cheaply: a step's number and the time), and a thread of its own logs
//! the window's being stuck in a step, which the stuck thread itself can't.
//!
//! Also what's kept out of the log: the names of the files played, which the log's writer
//! masks wherever they turn up.

use std::io::Write;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// What the window's thread or the engine's is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Step {
    Idle,
    // The window's.
    Events,
    TakingFrames,
    Uploading,
    Panel,
    Acquiring,
    Drawing,
    Presenting,
    Resizing,
    Polling,
    // The engine's.
    Decoding,
    Enhancing,
    Sending,
    WaitingForSlots,
    WaitingForCommands,
}

const STEPS: [Step; 15] = [
    Step::Idle,
    Step::Events,
    Step::TakingFrames,
    Step::Uploading,
    Step::Panel,
    Step::Acquiring,
    Step::Drawing,
    Step::Presenting,
    Step::Resizing,
    Step::Polling,
    Step::Decoding,
    Step::Enhancing,
    Step::Sending,
    Step::WaitingForSlots,
    Step::WaitingForCommands,
];

/// One thread's step and when it began (ms since the start).
struct Beat {
    step: AtomicUsize,
    since: AtomicU64,
}

impl Beat {
    const fn new() -> Self {
        Self { step: AtomicUsize::new(0), since: AtomicU64::new(0) }
    }

    fn set(&self, step: Step) {
        self.since.store(now_ms(), Ordering::Relaxed);
        self.step.store(step as usize, Ordering::Relaxed);
    }

    fn get(&self) -> (Step, u64) {
        let step = STEPS.get(self.step.load(Ordering::Relaxed)).copied().unwrap_or(Step::Idle);
        (step, now_ms().saturating_sub(self.since.load(Ordering::Relaxed)))
    }
}

static WINDOW: Beat = Beat::new();
static ENGINE: Beat = Beat::new();

fn start() -> Instant {
    static START: OnceLock<Instant> = OnceLock::new();
    *START.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    start().elapsed().as_millis() as u64
}

/// The window's thread is now doing `step`.
pub fn window(step: Step) {
    WINDOW.set(step);
}

/// The engine's thread is now doing `step`.
pub fn engine(step: Step) {
    ENGINE.set(step);
}

/// How long the window's thread may stay in a step (but waiting for events) before it's
/// logged as stuck.
const STUCK: Duration = Duration::from_secs(3);

/// Starts the watchdog thread.
pub fn spawn() {
    start();
    let _ = std::thread::Builder::new().name("watchdog".into()).spawn(|| {
        let mut logged = None;
        loop {
            std::thread::sleep(Duration::from_millis(500));
            let (step, ms) = WINDOW.get();
            let stuck = step != Step::Idle && ms > STUCK.as_millis() as u64;
            if stuck && logged != Some(WINDOW.since.load(Ordering::Relaxed)) {
                logged = Some(WINDOW.since.load(Ordering::Relaxed));
                let (e, ems) = ENGINE.get();
                log::warn!(
                    "the window's been stuck {:.1} s {step:?}; the engine's {e:?} for {:.1} s",
                    ms as f64 / 1000.0,
                    ems as f64 / 1000.0
                );
            } else if !stuck && logged.is_some() {
                log::warn!("the window's going again");
                logged = None;
            }
        }
    });
}

/// Names masked in the log: the files played, their folders, their names.
fn secrets() -> &'static Mutex<Vec<String>> {
    static S: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(Vec::new()))
}

/// Keeps `path` (and its folder, name and stem) out of the log.
pub fn keep_out(path: &std::path::Path) {
    let mut v: Vec<String> = Vec::new();
    for p in [Some(path), path.parent()].into_iter().flatten() {
        let s = p.to_string_lossy();
        if s.len() > 3 {
            v.push(s.into_owned());
            v.push(p.to_string_lossy().replace('\\', "/"));
        }
    }
    for part in [path.file_name(), path.file_stem()].into_iter().flatten() {
        let s = part.to_string_lossy();
        if s.chars().count() >= 3 {
            v.push(s.into_owned());
        }
    }
    let mut s = secrets().lock().unwrap();
    for x in v {
        if !s.contains(&x) {
            s.push(x);
        }
    }
    // Longest first, so a path goes before the name within it.
    s.sort_by_key(|x| std::cmp::Reverse(x.len()));
}

/// `line` with the names kept out masked, and anything else that looks like a path too.
pub fn mask(line: &str) -> String {
    let mut out = line.to_string();
    for s in secrets().lock().unwrap().iter() {
        if out.contains(s.as_str()) {
            out = out.replace(s.as_str(), "<file>");
        }
    }
    mask_paths(&out)
}

/// Drive paths (C:\..., C:/...), network ones (\\server\...) and home ones (/home/...),
/// to the next space, quote or bracket.
fn mask_paths(line: &str) -> String {
    let b = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < b.len() {
        let drive = i + 2 < b.len()
            && b[i].is_ascii_alphabetic()
            && b[i + 1] == b':'
            && (b[i + 2] == b'\\' || b[i + 2] == b'/')
            && (i == 0 || !b[i - 1].is_ascii_alphanumeric());
        let unc = b[i..].starts_with(b"\\\\") && b.get(i + 2).is_some_and(|c| c.is_ascii_alphanumeric());
        let home =
            ["/home/", "/mnt/", "/media/", "/Users/", "/run/media/"].iter().any(|p| b[i..].starts_with(p.as_bytes()))
                && (i == 0 || !b[i - 1].is_ascii_alphanumeric());
        if drive || unc || home {
            out.push_str("<path>");
            while i < b.len() && !matches!(b[i], b' ' | b'"' | b'\'' | b')' | b']' | b'>' | b',') {
                i += 1;
            }
            continue;
        }
        let ch = line[i..].chars().next().expect("in bounds");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The log file's writer: masks each line, and stops at a size (a run that logs without
/// end shouldn't fill the disc).
pub struct Masked {
    file: std::fs::File,
    written: u64,
    pending: Vec<u8>,
}

const MOST: u64 = 64 << 20;

impl Masked {
    pub fn new(file: std::fs::File) -> Self {
        Self { file, written: 0, pending: Vec::new() }
    }
}

impl Write for Masked {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(buf);
        while let Some(n) = self.pending.iter().position(|&c| c == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=n).collect();
            if self.written < MOST {
                let masked = mask(&String::from_utf8_lossy(&line));
                self.written += masked.len() as u64;
                self.file.write_all(masked.as_bytes())?;
                if self.written >= MOST {
                    self.file.write_all(b"(the log stops here: it's big enough)\n")?;
                }
            }
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_masked() {
        assert_eq!(mask_paths(r"opened C:\Videos\a b.mp4 ok"), "opened <path> b.mp4 ok");
        assert_eq!(mask_paths(r"from '\\nas\share\x.mkv'"), "from '<path>'");
        assert_eq!(mask_paths("at /home/someone/v.mp4, then"), "at <path>, then");
        assert_eq!(mask_paths("ratio 16:9 and 1:2/3 stay"), "ratio 16:9 and 1:2/3 stay");
    }

    #[test]
    fn names_kept_out_are_masked_whole() {
        keep_out(std::path::Path::new("/srv/clips/holiday trip.mp4"));
        let m = mask("decoding holiday trip.mp4 (holiday trip) from /srv/clips/holiday trip.mp4");
        assert!(!m.contains("holiday"), "{m}");
        assert!(!m.contains("/srv/clips"), "{m}");
    }
}
