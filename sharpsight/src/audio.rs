//! The sound: one audio stream decoded on a thread of its own into the output device, whose
//! position is then the clock the picture follows.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use anyhow::Result;
use sharpsight_audio::{Options, Output, Pushed};
use sharpsight_media::{AudioDecoder, AudioOutput};

use crate::demux::{Demuxer, Item, Role};

/// Requests to the audio thread.
#[derive(Default)]
struct Ctl {
    /// Switch to this stream (None: no sound), starting at this position.
    switch: Option<(Option<usize>, f64)>,
    quit: bool,
}

struct Shared {
    ctl: Mutex<Ctl>,
    changed: Condvar,
    /// Everything's decoded and pushed: the clock goes back to the wall's once it's heard.
    finished: AtomicBool,
}

pub struct Audio {
    output: Arc<Output>,
    shared: Arc<Shared>,
    stream: Option<usize>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Audio {
    /// Plays audio `stream` (or none, till one's selected), on the default device. `start`
    /// is the file time positions count from. None if there's no output device.
    pub fn start(demuxer: Arc<Demuxer>, stream: Option<usize>, start: f64, opts: Options) -> Result<Option<Self>> {
        let Some(output) = Output::open(opts)? else {
            log::info!("no audio output device: the picture runs on its own clock");
            return Ok(None);
        };
        let output = Arc::new(output);
        log::info!("audio on {} ({} Hz, {} channels)", output.device_name(), output.rate(), output.channels());
        let shared = Arc::new(Shared {
            ctl: Mutex::new(Ctl { switch: Some((stream, 0.0)), quit: false }),
            changed: Condvar::new(),
            finished: AtomicBool::new(false),
        });
        let (o, s) = (output.clone(), shared.clone());
        let thread = std::thread::Builder::new()
            .name("audio".into())
            .spawn(move || run(&demuxer, &o, &s, start))
            .expect("starting the audio thread");
        Ok(Some(Self { output, shared, stream, thread: Some(thread) }))
    }

    pub fn output(&self) -> &Output {
        &self.output
    }

    /// The stream playing.
    pub fn stream(&self) -> Option<usize> {
        self.stream
    }

    /// Plays `stream` instead (None: silence), from `at` (seconds, as positions).
    pub fn select(&mut self, stream: Option<usize>, at: f64) {
        self.stream = stream;
        self.output.flush();
        self.shared.finished.store(false, Ordering::Relaxed);
        self.shared.ctl.lock().unwrap().switch = Some((stream, at));
        self.shared.changed.notify_all();
    }

    /// After the demuxer's seeked: drops the sound queued from before.
    pub fn seeked(&self) {
        self.shared.finished.store(false, Ordering::Relaxed);
        self.output.flush();
    }

    /// The position heard now, while there's sound to go by.
    pub fn position(&self) -> Option<f64> {
        let p = self.output.position()?;
        if self.stream.is_none() || self.shared.finished.load(Ordering::Relaxed) && self.output.stats().queued <= 0.0 {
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
        self.output.flush();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(demuxer: &Demuxer, output: &Output, shared: &Shared, start: f64) {
    let format = AudioOutput { rate: output.rate(), channels: output.channels() as u32 };
    let channels = format.channels as usize;
    let mut current: Option<(usize, AudioDecoder, crate::demux::StreamReader)> = None;
    let mut serial = 0;
    // Sound before this (file time) is dropped: after a seek, or switching tracks.
    let mut drop_before: Option<f64> = None;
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
            if let Some((old, ..)) = current.take() {
                demuxer.set_role(old, Role::Passive);
            }
            if let Some(s) = stream {
                let made = AudioDecoder::new(&demuxer.media(), s, format);
                match made {
                    Ok(d) => {
                        demuxer.set_role(s, Role::Active);
                        let reader = demuxer.reader(s);
                        serial = reader.serial().0;
                        drop_before = Some(at + start);
                        current = Some((s, d, reader));
                        log::debug!("audio: playing stream {s} from {at:.3}");
                    }
                    Err(e) => log::warn!("audio stream {s}: {e:#}"),
                }
            }
            continue;
        }
        let Some((_, decoder, reader)) = &mut current else { continue };

        // Decoded sound out.
        loop {
            let chunk = match decoder.receive() {
                Ok(Some(c)) => c,
                Ok(None) => break,
                Err(e) => {
                    log::warn!("{e:#}");
                    break;
                }
            };
            if reader.serial().0 != serial {
                break;
            }
            let mut samples = &chunk.samples[..];
            let mut pts = chunk.pts;
            if let Some(t) = drop_before {
                let frames = samples.len() / channels.max(1);
                let skip = (((t - pts) * format.rate as f64).round().max(0.0) as usize).min(frames);
                samples = &samples[skip * channels..];
                pts += skip as f64 / format.rate as f64;
                if samples.is_empty() {
                    continue;
                }
                drop_before = None;
            }
            if output.push(pts - start, samples) == Pushed::Flushed {
                // A seek or switch meanwhile: the rest of this is from before.
                break;
            }
        }
        if decoder.finished() {
            shared.finished.store(true, Ordering::Relaxed);
        }

        // Packets in.
        let Some((s, item)) = reader.next(Duration::from_millis(50)) else { continue };
        if s != serial {
            // A seek.
            decoder.flush();
            output.flush();
            serial = s;
            drop_before = Some(reader.serial().1);
            shared.finished.store(false, Ordering::Relaxed);
        }
        let sent = match item {
            Item::Packet(p) => decoder.send(&p),
            Item::End => decoder.send_eof(),
        };
        if let Err(e) = sent {
            log::warn!("{e:#}");
        }
    }
}
