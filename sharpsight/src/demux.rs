//! Reads the file's packets on a thread of its own and queues each stream's for whoever
//! decodes it (video, audio, subtitles), reading ahead until every busy stream has some
//! queued and the total's big enough. A seek clears the queues and starts a new serial, so
//! decoders know to flush.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use sharpsight_media::{Media, MediaInfo, Packet};

/// Read on until this much is queued, as long as no busy stream's queue is empty.
const ENOUGH_BYTES: usize = 24 << 20;
/// Never more than this (a file whose streams are badly interleaved).
const MAX_BYTES: usize = 256 << 20;

pub enum Item {
    Packet(Packet),
    /// The file ended.
    End,
}

struct Queue {
    items: VecDeque<Item>,
    /// Sparse streams (subtitles) can be empty without the reader having to read on.
    sparse: bool,
}

struct State {
    queues: HashMap<usize, Queue>,
    bytes: usize,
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
    /// Starts reading `media`, queueing packets of `streams` (index, sparse).
    pub fn start(media: Media, streams: &[(usize, bool)]) -> Self {
        let info = media.info().clone();
        let queues =
            streams.iter().map(|&(s, sparse)| (s, Queue { items: VecDeque::new(), sparse })).collect::<HashMap<_, _>>();
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                queues,
                bytes: 0,
                serial: 0,
                seek: None,
                target: 0.0,
                ended: false,
                quit: false,
                error: None,
            }),
            changed: Condvar::new(),
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new()
            .name("demux".into())
            .spawn(move || read(media, &s))
            .expect("starting the demux thread");
        Self { shared, info, thread: Some(thread) }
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
        let mut st = self.shared.state.lock().unwrap();
        st.serial += 1;
        st.seek = Some(secs);
        st.target = secs;
        for q in st.queues.values_mut() {
            q.items.clear();
        }
        st.bytes = 0;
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

fn read(mut media: Media, shared: &Shared) {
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
                let starving = st.queues.values().any(|q| !q.sparse && q.items.is_empty());
                let room = st.bytes < ENOUGH_BYTES || (starving && st.bytes < MAX_BYTES);
                if !st.ended && room {
                    break;
                }
                st = shared.changed.wait(st).unwrap();
            }
            st.seek.take()
        };
        if let Some(secs) = seek {
            if let Err(e) = media.seek(secs) {
                log::warn!("{e:#}");
            }
            continue;
        }
        let packet = media.read_packet();
        let mut st = shared.state.lock().unwrap();
        if st.seek.is_some() {
            // Read from before the seek: drop it.
            continue;
        }
        match packet {
            Ok(Some(p)) => {
                if let Some(q) = st.queues.get_mut(&p.stream) {
                    let size = p.size;
                    q.items.push_back(Item::Packet(p));
                    st.bytes += size;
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
            if let Some(item) = st.queues.get_mut(&self.stream).and_then(|q| q.items.pop_front()) {
                if let Item::Packet(p) = &item {
                    st.bytes = st.bytes.saturating_sub(p.size);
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
