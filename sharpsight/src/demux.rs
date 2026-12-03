//! Reads the file's packets on a thread of its own and queues each stream's for whoever
//! decodes it (video, audio, subtitles), reading ahead until every busy stream has some
//! queued and the total's big enough. A seek clears the queues and starts a new serial, so
//! decoders know to flush.
//!
//! Streams nobody's playing (the other audio tracks) are queued too, but only the last few
//! seconds behind the video, so switching to one starts at once from what's queued.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use sharpsight_media::{Media, MediaInfo, Packet};

/// Read on until this much is queued, as long as no busy stream's queue is empty.
const ENOUGH_BYTES: usize = 24 << 20;
/// Never more than this (a file whose streams are badly interleaved).
const MAX_BYTES: usize = 256 << 20;
/// How far behind the video's reading a passive stream's queue reaches.
const PASSIVE_KEEP: f64 = 3.0;

/// How a stream's queue is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Being played: reading keeps it fed.
    Active,
    /// Being played, but can go without packets for long stretches (subtitles).
    Sparse,
    /// Not being played: kept short, for a quick switch to it.
    Passive,
}

pub enum Item {
    Packet(Packet),
    /// The file ended.
    End,
}

struct Queue {
    items: VecDeque<Item>,
    role: Role,
    /// Bytes of packets in it.
    bytes: usize,
}

impl Queue {
    fn counted(&self) -> bool {
        self.role != Role::Passive
    }
}

struct State {
    queues: HashMap<usize, Queue>,
    /// Bytes queued in active and sparse queues.
    bytes: usize,
    /// The time of the last packet taken from an active queue (file time).
    taken: f64,
    serial: u64,
    seek: Option<f64>,
    /// Where the last seek was to (file time).
    target: f64,
    ended: bool,
    quit: bool,
    error: Option<String>,
}

struct Shared {
    state: Mutex<State>,
    /// Signalled when something's queued, taken, or asked for.
    changed: Condvar,
}

/// The reading thread; stopped when dropped.
pub struct Demuxer {
    shared: Arc<Shared>,
    media: Arc<Mutex<Media>>,
    info: MediaInfo,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// One stream's end of the queues.
#[derive(Clone)]
pub struct StreamReader {
    shared: Arc<Shared>,
    stream: usize,
}

impl Demuxer {
    /// Starts reading `media`, queueing packets of `streams`.
    pub fn start(media: Media, streams: &[(usize, Role)]) -> Self {
        let info = media.info().clone();
        let queues = streams
            .iter()
            .map(|&(s, role)| (s, Queue { items: VecDeque::new(), role, bytes: 0 }))
            .collect::<HashMap<_, _>>();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queues,
                bytes: 0,
                taken: f64::NEG_INFINITY,
                serial: 0,
                seek: None,
                target: 0.0,
                ended: false,
                quit: false,
                error: None,
            }),
            changed: Condvar::new(),
        });
        let media = Arc::new(Mutex::new(media));
        let (s, m) = (shared.clone(), media.clone());
        let thread = std::thread::Builder::new()
            .name("demux".into())
            .spawn(move || read(&m, &s))
            .expect("starting the demux thread");
        Self { shared, media, info, thread: Some(thread) }
    }

    /// The file, for opening decoders on it (reading waits meanwhile).
    pub fn media(&self) -> MutexGuard<'_, Media> {
        self.media.lock().unwrap()
    }

    /// Changes how `stream`'s queue is kept.
    pub fn set_role(&self, stream: usize, role: Role) {
        let mut st = self.shared.state.lock().unwrap();
        let Some(q) = st.queues.get_mut(&stream) else { return };
        let (was, size) = (q.counted(), q.bytes);
        q.role = role;
        let now = q.counted();
        match (was, now) {
            (false, true) => st.bytes += size,
            (true, false) => st.bytes = st.bytes.saturating_sub(size),
            _ => {}
        }
        self.shared.changed.notify_all();
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    pub fn reader(&self, stream: usize) -> StreamReader {
        StreamReader { shared: self.shared.clone(), stream }
    }

    /// Goes to the keyframe at or before `secs` (file time). Returns the new serial:
    /// packets from then on carry it.
    pub fn seek(&self, secs: f64) -> u64 {
        self.seek_before(secs, secs)
    }

    /// As [`seek`](Self::seek), but reading from the keyframe at or before `from`, earlier
    /// than `target` (where what's before is dropped): for when the keyframe found for
    /// `target` turned out to be after it.
    pub fn seek_before(&self, from: f64, target: f64) -> u64 {
        let mut st = self.shared.state.lock().unwrap();
        st.serial += 1;
        st.seek = Some(from);
        st.target = target;
        for q in st.queues.values_mut() {
            q.items.clear();
            q.bytes = 0;
        }
        st.bytes = 0;
        st.taken = f64::NEG_INFINITY;
        st.ended = false;
        self.shared.changed.notify_all();
        st.serial
    }
}

impl Drop for Demuxer {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().quit = true;
        self.shared.changed.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn read(media: &Mutex<Media>, shared: &Shared) {
    loop {
        let seek = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.quit {
                    return;
                }
                if st.seek.is_some() {
                    break;
                }
                let starving = st.queues.values().any(|q| q.role == Role::Active && q.items.is_empty());
                let room = st.bytes < ENOUGH_BYTES || (starving && st.bytes < MAX_BYTES);
                if !st.ended && room {
                    break;
                }
                st = shared.changed.wait(st).unwrap();
            }
            st.seek.take()
        };
        if let Some(secs) = seek {
            if let Err(e) = media.lock().unwrap().seek(secs) {
                log::warn!("{e:#}");
            }
            continue;
        }
        let packet = media.lock().unwrap().read_packet();
        let mut st = shared.state.lock().unwrap();
        if st.seek.is_some() {
            // Read from before the seek: drop it.
            continue;
        }
        match packet {
            Ok(Some(p)) => {
                let taken = st.taken;
                if let Some(q) = st.queues.get_mut(&p.stream) {
                    let size = p.size;
                    q.items.push_back(Item::Packet(p));
                    q.bytes += size;
                    if q.counted() {
                        st.bytes += size;
                    } else {
                        // Only the last few seconds behind the video.
                        while let Some(Item::Packet(f)) = q.items.front()
                            && f.pts.or(f.dts).is_some_and(|t| t < taken - PASSIVE_KEEP)
                        {
                            q.bytes = q.bytes.saturating_sub(f.size);
                            q.items.pop_front();
                        }
                    }
                    shared.changed.notify_all();
                }
            }
            Ok(None) => {
                st.ended = true;
                for q in st.queues.values_mut() {
                    q.items.push_back(Item::End);
                }
                shared.changed.notify_all();
            }
            Err(e) => {
                log::error!("reading the file: {e:#}");
                st.error = Some(format!("{e:#}"));
                st.ended = true;
                for q in st.queues.values_mut() {
                    q.items.push_back(Item::End);
                }
                shared.changed.notify_all();
            }
        }
    }
}

impl StreamReader {
    /// The next packet and its serial, waiting up to `timeout` for one.
    pub fn next(&self, timeout: Duration) -> Option<(u64, Item)> {
        let mut st = self.shared.state.lock().unwrap();
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let serial = st.serial;
            if let Some(q) = st.queues.get_mut(&self.stream)
                && let Some(item) = q.items.pop_front()
            {
                let counted = q.counted();
                let active = q.role == Role::Active;
                if let Item::Packet(p) = &item {
                    q.bytes = q.bytes.saturating_sub(p.size);
                    if counted {
                        st.bytes = st.bytes.saturating_sub(p.size);
                    }
                    if active && let Some(t) = p.pts.or(p.dts) {
                        st.taken = st.taken.max(t);
                    }
                }
                self.shared.changed.notify_all();
                return Some((serial, item));
            }
            if st.quit {
                return None;
            }
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return None;
            }
            st = self.shared.changed.wait_timeout(st, left).unwrap().0;
        }
    }

    /// The current serial, and where its seek was to (file time).
    pub fn serial(&self) -> (u64, f64) {
        let st = self.shared.state.lock().unwrap();
        (st.serial, st.target)
    }

    /// Why reading stopped early, if it did.
    pub fn error(&self) -> Option<String> {
        self.shared.state.lock().unwrap().error.clone()
    }
}
