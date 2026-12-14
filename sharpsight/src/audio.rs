//! The sound: one audio stream decoded on a thread of its own into the output device, whose
//! position is then the clock the picture follows.
//!
//! With bitstreaming on, Dolby and DTS go out undecoded instead (wrapped in IEC 61937
//! bursts) for a receiver to decode, on the device opened exclusively in their format.
//! Whatever can't be sent that way is decoded as usual: other codecs, speeds other than 1x,
//! and formats the device turns down or loses. The thread swaps the output to suit each
//! track.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use sharpsight_audio::{BitstreamFormat, BitstreamKind, Options, Output, Pushed};
use sharpsight_media::{AudioDecoder, AudioOutput, Bitstream, BitstreamCodec, Packet, Spdif};

use crate::demux::{Demuxer, Item, Role, StreamReader};

/// Requests to the audio thread.
#[derive(Default)]
struct Ctl {
    /// Switch to this stream (None: no sound), starting at this position.
    switch: Option<(Option<usize>, f64)>,
    quit: bool,
}

/// What the user allows: bitstreaming, and whether the speed lets it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Prefs {
    passthrough: bool,
    normal_speed: bool,
}

struct Shared {
    ctl: Mutex<Ctl>,
    changed: Condvar,
    /// Everything's decoded and pushed: the clock goes back to the wall's once it's heard.
    finished: AtomicBool,
    /// The output now. The thread replaces it (bitstream or PCM); None while it does.
    output: Mutex<Option<Arc<Output>>>,
    prefs: Mutex<Prefs>,
    /// Ways of bitstreaming the device turned down or lost: decoded from then on.
    refused: Mutex<Vec<Bitstream>>,
}

pub struct Audio {
    shared: Arc<Shared>,
    stream: Option<usize>,
    /// Each audio stream's ways of bitstreaming, best first.
    options: Arc<HashMap<usize, Vec<Bitstream>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Sent when the worker's loop has returned, so `drop` can wait for it with a deadline
    /// instead of joining a thread a wedged sound driver may be holding forever.
    done: mpsc::Receiver<()>,
}

/// How long to wait for the sound device to answer before playing without it: WASAPI's
/// open can sit inside a locked or wedged device indefinitely, and these calls happen on
/// the UI thread (opening a file, closing one), where that's a white window and
/// "Not Responding" rather than silence.
const DEVICE_TIMEOUT: Duration = Duration::from_secs(5);

/// [`Output::open`] on a thread of its own, waited for no longer than [`DEVICE_TIMEOUT`]:
/// `Ok(None)` (the player runs on its own clock) if the device doesn't answer. A thread
/// left stuck in the driver is abandoned.
fn open_output(opts: Options) -> Result<Option<Output>> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("audio-open".into())
        .spawn(move || {
            let _ = tx.send(Output::open(opts));
        })
        .context("starting the audio opener")?;
    match rx.recv_timeout(DEVICE_TIMEOUT) {
        Ok(r) => r,
        Err(_) => {
            log::warn!("the sound device did not answer in time (locked?); playing without sound");
            Ok(None)
        }
    }
}

/// How a stream would play now: bitstreamed in this way, or (None) decoded.
fn wanted(options: &HashMap<usize, Vec<Bitstream>>, shared: &Shared, stream: Option<usize>) -> Option<Bitstream> {
    let prefs = *shared.prefs.lock().unwrap();
    if !prefs.passthrough || !prefs.normal_speed || !cfg!(windows) {
        return None;
    }
    let refused = shared.refused.lock().unwrap();
    options.get(&stream?)?.iter().find(|b| !refused.contains(b)).copied()
}

fn format(b: Bitstream) -> BitstreamFormat {
    let kind = match b.codec {
        BitstreamCodec::Ac3 => BitstreamKind::Ac3,
        BitstreamCodec::Eac3 => BitstreamKind::Eac3,
        BitstreamCodec::Dts => BitstreamKind::Dts,
        BitstreamCodec::DtsHd => BitstreamKind::DtsHd,
        BitstreamCodec::TrueHd => BitstreamKind::TrueHd,
    };
    BitstreamFormat { kind, rate: b.rate, channels: b.channels as u16 }
}

impl Audio {
    /// Plays audio `stream` (or none, till one's selected), on the default device. `start`
    /// is the file time positions count from. None if there's no output device.
    /// Bitstreams what it can if `passthrough` (and the speed's 1x).
    pub fn start(
        demuxer: Arc<Demuxer>,
        stream: Option<usize>,
        start: f64,
        opts: Options,
        passthrough: bool,
    ) -> Result<Option<Self>> {
        let Some(output) = open_output(opts.clone())? else {
            log::info!("no audio output device: the picture runs on its own clock");
            return Ok(None);
        };
        log::info!("audio on {} ({} Hz, {} channels)", output.device_name(), output.rate(), output.channels());
        let options: Arc<HashMap<_, _>> =
            Arc::new(demuxer.info().streams.iter().map(|s| (s.index, Bitstream::options(s))).collect());
        let shared = Arc::new(Shared {
            ctl: Mutex::new(Ctl { switch: Some((stream, 0.0)), quit: false }),
            changed: Condvar::new(),
            finished: AtomicBool::new(false),
            output: Mutex::new(Some(Arc::new(output))),
            prefs: Mutex::new(Prefs { passthrough, normal_speed: (opts.speed - 1.0).abs() < 1e-6 }),
            refused: Mutex::new(Vec::new()),
        });
        let (s, o) = (shared.clone(), options.clone());
        let (done_tx, done) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("audio".into())
            .spawn(move || {
                Worker { demuxer: &demuxer, shared: &s, options: &o, start, opts }.run();
                let _ = done_tx.send(());
            })
            .expect("starting the audio thread");
        Ok(Some(Self { shared, stream, options, thread: Some(thread), done }))
    }

    /// The output now (None for a moment while it's being replaced).
    pub fn output(&self) -> Option<Arc<Output>> {
        self.shared.output.lock().unwrap().clone()
    }

    /// Plays `stream` instead (None: silence), from `at` (seconds, as positions).
    pub fn select(&mut self, stream: Option<usize>, at: f64) {
        self.stream = stream;
        if let Some(o) = self.output() {
            o.flush();
        }
        self.shared.finished.store(false, Ordering::Relaxed);
        self.shared.ctl.lock().unwrap().switch = Some((stream, at));
        self.shared.changed.notify_all();
    }

    /// Whether to bitstream what can be, at this speed. `at` is where playback is (as
    /// positions), to pick up from if the output has to change. Call often: it also
    /// notices a bitstream's device going away, and goes back to decoding.
    pub fn prefer(&mut self, passthrough: bool, speed: f64, at: f64) {
        if self.shared.ctl.lock().unwrap().switch.is_some() {
            // A switch is on its way, and will look at these.
            return;
        }
        let prefs = Prefs { passthrough, normal_speed: (speed - 1.0).abs() < 1e-6 };
        let changed = std::mem::replace(&mut *self.shared.prefs.lock().unwrap(), prefs) != prefs;
        let output = self.output();
        let now = output.as_ref().and_then(|o| o.bitstream());
        let lost = output.as_ref().is_some_and(|o| o.lost());
        if lost {
            let sent =
                self.stream.and_then(|s| self.options.get(&s)?.iter().find(|b| Some(format(**b)) == now).copied());
            if let Some(b) = sent {
                log::warn!("the sound device stopped taking {}: decoding it instead", b.name());
                self.shared.refused.lock().unwrap().push(b);
            }
        }
        if lost || changed && wanted(&self.options, &self.shared, self.stream).map(format) != now {
            self.select(self.stream, at);
        }
    }

    /// What's being bitstreamed, for the readout: "Dolby TrueHD".
    pub fn bitstreaming(&self) -> Option<&'static str> {
        let f = self.output()?.bitstream()?;
        self.options.get(&self.stream?)?.iter().find(|b| format(**b) == f).map(|b| b.name())
    }

    /// After the demuxer's seeked: drops the sound queued from before.
    pub fn seeked(&self) {
        self.shared.finished.store(false, Ordering::Relaxed);
        if let Some(o) = self.output() {
            o.flush();
        }
    }

    /// The position heard now, while there's sound to go by.
    pub fn position(&self) -> Option<f64> {
        let output = self.output()?;
        let p = output.position()?;
        if self.stream.is_none() || self.shared.finished.load(Ordering::Relaxed) && output.stats().queued <= 0.0 {
            // Nothing (more) to hear: it'd hold still.
            return None;
        }
        Some(p)
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        self.shared.ctl.lock().unwrap().quit = true;
        self.shared.changed.notify_all();
        // Releases a push blocked on a full queue.
        if let Some(o) = self.output() {
            o.flush();
        }
        if let Some(t) = self.thread.take() {
            // This runs on the UI thread (closing or swapping a file): a worker held by a
            // locked sound device is left behind rather than freezing the window with it.
            if self.done.recv_timeout(DEVICE_TIMEOUT).is_err() {
                log::warn!("the audio thread is stuck in the sound driver; leaving it behind");
                std::mem::forget(t);
            }
        }
    }
}

/// Where a stream's packets go.
enum Sink {
    Decode(AudioDecoder),
    /// Bitstreamed: the bursts, and the time of the first packet in what hasn't come out
    /// yet (TrueHD gathers 24 to a burst).
    Wrap(Spdif, Option<f64>),
}

/// The stream playing.
struct Playing {
    stream: usize,
    sink: Sink,
    reader: StreamReader,
    output: Arc<Output>,
}

struct Worker<'a> {
    demuxer: &'a Demuxer,
    shared: &'a Shared,
    options: &'a HashMap<usize, Vec<Bitstream>>,
    start: f64,
    opts: Options,
}

impl Worker<'_> {
    /// An output for playing `stream` as things stand: the one there is if it's right,
    /// else a new one, decoding when the device won't bitstream. None if there's no device.
    fn output_for(&self, stream: usize) -> Option<(Arc<Output>, Option<Bitstream>)> {
        loop {
            let want = wanted(self.options, self.shared, Some(stream));
            let current = self.shared.output.lock().unwrap().clone();
            if let Some(o) = current
                && o.bitstream() == want.map(format)
                && !o.lost()
            {
                return Some((o, want));
            }
            if let Some(b) = want
                && let Err(e) = Output::can_bitstream(format(b))
            {
                // Turned down without closing the output there is.
                log::info!("not bitstreaming {}: {e:#}; decoding it instead", b.name());
                self.shared.refused.lock().unwrap().push(b);
                continue;
            }
            // Close the old one first: an exclusive stream needs the device to itself, and
            // nothing else can open while one has it.
            if let Some(old) = self.shared.output.lock().unwrap().take() {
                let since = Instant::now();
                while Arc::strong_count(&old) > 1 && since.elapsed() < Duration::from_millis(200) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                drop(old);
            }
            let opened = match want {
                Some(b) => match Output::open_bitstream(self.opts.clone(), format(b)) {
                    Ok(o) => Some(o),
                    Err(e) => {
                        log::info!("not bitstreaming {}: {e:#}; decoding it instead", b.name());
                        self.shared.refused.lock().unwrap().push(b);
                        continue;
                    }
                },
                // On this thread (not the UI's) an unbounded open is fine: it waits out a
                // temporarily locked device and recovers when it's free, and `drop`'s wait
                // on this worker is bounded.
                None => Output::open(self.opts.clone()).unwrap_or_else(|e| {
                    log::warn!("no sound: {e:#}");
                    None
                }),
            };
            let o = Arc::new(opened?);
            *self.shared.output.lock().unwrap() = Some(o.clone());
            return Some((o, want));
        }
    }

    fn sink(&self, stream: usize, output: &Output, how: Option<Bitstream>) -> Result<Sink> {
        let media = self.demuxer.media();
        Ok(match how {
            Some(b) => Sink::Wrap(Spdif::new(&media, stream, b)?, None),
            None => {
                let format = AudioOutput { rate: output.rate(), channels: output.channels() as u32 };
                Sink::Decode(AudioDecoder::new(&media, stream, format)?)
            }
        })
    }

    fn run(self) {
        let (demuxer, shared, start) = (self.demuxer, self.shared, self.start);
        let mut current: Option<Playing> = None;
        let mut serial = 0;
        // Sound before this (file time) is dropped: after a seek, or switching tracks.
        let mut drop_before: Option<f64> = None;
        let mut buf = Vec::new();
        loop {
            // Requests.
            let switch = {
                let mut ctl = shared.ctl.lock().unwrap();
                if ctl.quit {
                    return;
                }
                if current.is_none() && ctl.switch.is_none() {
                    // No sound: wait to be asked for some.
                    ctl = shared.changed.wait_while(ctl, |c| !c.quit && c.switch.is_none()).unwrap();
                    if ctl.quit {
                        return;
                    }
                }
                ctl.switch.take()
            };
            if let Some((stream, at)) = switch {
                if let Some(old) = current.take() {
                    demuxer.set_role(old.stream, Role::Passive);
                }
                if let Some(s) = stream {
                    let Some((output, how)) = self.output_for(s) else { continue };
                    match self.sink(s, &output, how) {
                        Ok(sink) => {
                            demuxer.set_role(s, Role::Active);
                            let reader = demuxer.reader(s);
                            serial = reader.serial().0;
                            drop_before = Some(at + start);
                            current = Some(Playing { stream: s, sink, reader, output });
                            log::debug!(
                                "audio: playing stream {s} from {at:.3}{}",
                                how.map_or(String::new(), |b| format!(", bitstreamed as {b:?}"))
                            );
                        }
                        Err(e) => log::warn!("audio stream {s}: {e:#}"),
                    }
                }
                continue;
            }
            let Some(p) = &mut current else { continue };

            // Decoded sound out.
            if let Sink::Decode(decoder) = &mut p.sink {
                let rate = p.output.rate() as f64;
                let channels = p.output.channels() as usize;
                loop {
                    let chunk = match decoder.receive() {
                        Ok(Some(c)) => c,
                        Ok(None) => break,
                        Err(e) => {
                            log::warn!("{e:#}");
                            break;
                        }
                    };
                    if p.reader.serial().0 != serial {
                        break;
                    }
                    let mut samples = &chunk.samples[..];
                    let mut pts = chunk.pts;
                    if let Some(t) = drop_before {
                        let frames = samples.len() / channels.max(1);
                        let skip = (((t - pts) * rate).round().max(0.0) as usize).min(frames);
                        samples = &samples[skip * channels..];
                        pts += skip as f64 / rate;
                        if samples.is_empty() {
                            continue;
                        }
                        drop_before = None;
                    }
                    if p.output.push(pts - start, samples) == Pushed::Flushed {
                        // A seek or switch meanwhile: the rest of this is from before.
                        break;
                    }
                }
                if decoder.finished() {
                    shared.finished.store(true, Ordering::Relaxed);
                }
            }

            // Packets in.
            let Some((sn, item)) = p.reader.next(Duration::from_millis(50)) else { continue };
            if sn != serial {
                // A seek.
                match &mut p.sink {
                    Sink::Decode(d) => d.flush(),
                    Sink::Wrap(spdif, pending) => {
                        // A fresh muxer, without part of a TrueHD frame from before.
                        if let Ok(fresh) = Spdif::new(&demuxer.media(), p.stream, spdif.format()) {
                            *spdif = fresh;
                        }
                        *pending = None;
                    }
                }
                p.output.flush();
                serial = sn;
                drop_before = Some(p.reader.serial().1);
                shared.finished.store(false, Ordering::Relaxed);
            }
            match (&mut p.sink, item) {
                (Sink::Decode(d), Item::Packet(packet)) => {
                    if let Err(e) = d.send(&packet) {
                        log::warn!("{e:#}");
                    }
                }
                (Sink::Decode(d), Item::End) => {
                    if let Err(e) = d.send_eof() {
                        log::warn!("{e:#}");
                    }
                }
                (Sink::Wrap(spdif, pending), Item::Packet(packet)) => {
                    let Some(pts) = packet.pts else { continue };
                    if let Some(t) = drop_before {
                        // Whole packets only: a burst can't be cut.
                        if pts + packet.duration.unwrap_or(0.0) <= t + 1e-6 {
                            continue;
                        }
                        drop_before = None;
                    }
                    pending.get_or_insert(pts);
                    if wrap(spdif, &packet, &mut buf) {
                        let at = pending.take().unwrap_or(pts);
                        let _ = p.output.push(at - start, &buf);
                    }
                }
                (Sink::Wrap(..), Item::End) => shared.finished.store(true, Ordering::Relaxed),
            }
        }
    }
}

/// Wraps a packet into `buf` as the samples to push (16-bit words over 32768). False if it
/// made nothing yet.
fn wrap(spdif: &mut Spdif, packet: &Packet, buf: &mut Vec<f32>) -> bool {
    let bytes = match spdif.wrap(packet) {
        Ok(b) => b,
        Err(e) => {
            log::debug!("{e:#}");
            return false;
        }
    };
    buf.clear();
    buf.extend(bytes.as_chunks::<2>().0.iter().map(|&w| i16::from_le_bytes(w) as f32 / 32_768.0));
    !buf.is_empty()
}
