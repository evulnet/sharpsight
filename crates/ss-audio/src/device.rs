//! The output device: opening the default one, the callback, reopening when it goes away
//! (unplugged, or the system default changed), and a stand-in that keeps the clock running
//! while there's no device at all.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{ErrorKind, SampleFormat, StreamConfig};

use crate::engine::{CHUNK, Engine};
use crate::{Core, Layout, Options, Shared};

/// Messages to the supervisor.
pub(crate) enum Event {
    /// Stream number `.0` failed and needs replacing.
    Lost(u64),
    Stop,
}

pub(crate) struct Opened {
    pub core: Core,
    pub layout: Layout,
    pub name: Arc<Mutex<String>>,
    /// The supervisor's mailbox, its thread, and a signal sent when the thread has stopped
    /// (so a wedged sound driver can't turn `Output`'s drop into an unbounded join).
    /// `Receiver` isn't `Sync`; the `Mutex` is what keeps `Output: Sync`.
    pub supervisor: (Sender<Event>, JoinHandle<()>, Mutex<Receiver<()>>),
}

/// How often to try again for a device while there's none.
const RETRY: Duration = Duration::from_secs(1);

pub(crate) fn open_default(opts: &Options) -> Result<Option<Opened>> {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else {
        log::warn!("no sound output device; playing without sound");
        return Ok(None);
    };
    // The default config is the shared-mode mix format on Windows: decoding to it means
    // the system mixer doesn't resample again.
    let config = device.default_output_config().context("querying the sound output device")?;
    let (rate, channels) = (config.sample_rate(), config.channels());
    let layout = layout(channels);
    let (core, engine) = Core::new(rate, channels, opts, channel_map(host.id(), channels), false)?;
    let engine = Arc::new(Mutex::new(engine));
    let (tx, rx) = mpsc::channel();
    let link = Link { shared: core.shared.clone(), engine, events: tx.clone() };
    let stream = link.build(&device, 0)?;
    let name = Arc::new(Mutex::new(device_name(&device)));
    log::info!(
        "sound output: {} at {rate} Hz, {channels} channels (mask {:#x}{})",
        name.lock().unwrap(),
        layout.mask,
        if layout.from_device { "" } else { ", assumed" }
    );
    let (done_tx, done_rx) = mpsc::channel();
    let thread = {
        let name = name.clone();
        std::thread::Builder::new()
            .name("audio-supervisor".into())
            .spawn(move || {
                supervise(link, rx, stream, name);
                let _ = done_tx.send(());
            })
            .context("starting the audio supervisor")?
    };
    Ok(Some(Opened { core, layout, name, supervisor: (tx, thread, Mutex::new(done_rx)) }))
}

/// What a stream's callbacks need.
struct Link {
    shared: Arc<Shared>,
    engine: Arc<Mutex<Engine>>,
    events: Sender<Event>,
}

impl Link {
    /// Opens a stream on `device` in our format and starts it. `id` tells its errors apart
    /// from an older stream's.
    fn build(&self, device: &cpal::Device, id: u64) -> Result<cpal::Stream> {
        let (rate, channels) = (self.shared.rate, self.shared.channels);
        let config = StreamConfig { channels, sample_rate: rate, buffer_size: cpal::BufferSize::Default };
        let stream = match sample_format(device, rate, channels)? {
            SampleFormat::F32 => self.build_as::<f32>(device, config, id),
            SampleFormat::F64 => self.build_as::<f64>(device, config, id),
            SampleFormat::I16 => self.build_as::<i16>(device, config, id),
            SampleFormat::U16 => self.build_as::<u16>(device, config, id),
            SampleFormat::I32 => self.build_as::<i32>(device, config, id),
            SampleFormat::I8 => self.build_as::<i8>(device, config, id),
            SampleFormat::U8 => self.build_as::<u8>(device, config, id),
            other => bail!("the sound device wants {other:?} samples, which aren't supported"),
        }
        .with_context(|| format!("opening the sound device at {rate} Hz, {channels} channels"))?;
        stream.play().context("starting the sound")?;
        Ok(stream)
    }

    fn build_as<T: cpal::SizedSample + cpal::FromSample<f32>>(
        &self,
        device: &cpal::Device,
        config: StreamConfig,
        id: u64,
    ) -> Result<cpal::Stream, cpal::Error> {
        let (shared, engine) = (self.shared.clone(), self.engine.clone());
        let (events, err_shared) = (self.events.clone(), self.shared.clone());
        device.build_output_stream::<T, _, _>(
            config,
            move |out: &mut [T], info: &cpal::OutputCallbackInfo| {
                let now = shared.now();
                let ts = info.timestamp();
                let latency = ts.playback.checked_duration_since(ts.callback).map_or(0, |d| d.as_nanos() as i64);
                // Only ever contended while the supervisor hands over between streams.
                match engine.try_lock() {
                    Ok(mut e) => e.fill(out, now, latency),
                    Err(_) => out.fill(T::from_sample(0.0f32)),
                }
            },
            move |e: cpal::Error| match e.kind() {
                ErrorKind::Xrun => {
                    err_shared.underruns.fetch_add(1, Ordering::Relaxed);
                }
                ErrorKind::DeviceChanged => log::info!("sound rerouted to the new default device"),
                ErrorKind::RealtimeDenied => log::debug!("sound: {e}"),
                ErrorKind::StreamInvalidated
                | ErrorKind::DeviceNotAvailable
                | ErrorKind::HostUnavailable
                | ErrorKind::DeviceBusy
                | ErrorKind::BackendError => {
                    log::warn!("sound output lost: {e}");
                    let _ = events.send(Event::Lost(id));
                }
                _ => log::warn!("sound output: {e}"),
            },
            None,
        )
    }
}

/// f32 if the device takes it in our format (no conversion at all), else its default.
fn sample_format(device: &cpal::Device, rate: u32, channels: u16) -> Result<SampleFormat> {
    let f32_ok = device.supported_output_configs().is_ok_and(|mut c| {
        c.any(|r| r.channels() == channels && r.sample_format() == SampleFormat::F32 && r.contains_rate(rate))
    });
    if f32_ok {
        return Ok(SampleFormat::F32);
    }
    Ok(device.default_output_config().context("querying the sound output device")?.sample_format())
}

/// The default output device's name, for display.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn default_name() -> String {
    cpal::default_host().default_output_device().map_or_else(|| "default device".to_string(), |d| device_name(&d))
}

fn device_name(device: &cpal::Device) -> String {
    device.description().map_or_else(|_| "default device".to_string(), |d| d.name().to_string())
}

/// Owns the stream: replaces it when it's lost, and renders on the wall clock while there
/// isn't one, so the clock (and the decoder) carry on.
fn supervise(link: Link, events: Receiver<Event>, stream: cpal::Stream, name: Arc<Mutex<String>>) {
    let shared = link.shared.clone();
    let (mut stream, mut id) = (Some(stream), 0u64);
    let mut last_try: Option<Instant> = None;
    let mut warned = false;
    // The stand-in's start and frames rendered.
    let mut standin: Option<(Instant, u64)> = None;
    let ch = shared.channels as usize;
    let mut scratch = vec![0f32; CHUNK * ch];
    loop {
        let wait = if stream.is_some() { Duration::from_secs(60) } else { Duration::from_millis(10) };
        match events.recv_timeout(wait) {
            Ok(Event::Stop) | Err(RecvTimeoutError::Disconnected) => break,
            Ok(Event::Lost(lost)) if lost == id && stream.is_some() => {
                drop(stream.take());
                last_try = None;
            }
            Ok(Event::Lost(_)) | Err(RecvTimeoutError::Timeout) => {}
        }
        if stream.is_some() {
            continue;
        }
        if last_try.is_none_or(|t| t.elapsed() >= RETRY) {
            last_try = Some(Instant::now());
            match reopen(&link, id + 1) {
                Ok((s, n)) => {
                    id += 1;
                    stream = Some(s);
                    standin = None;
                    warned = false;
                    shared.reopens.fetch_add(1, Ordering::Relaxed);
                    log::info!("sound output reopened on {n}");
                    *name.lock().unwrap() = n;
                    continue;
                }
                Err(e) if !warned => {
                    log::warn!("no sound output for now ({e:#}); retrying");
                    warned = true;
                }
                Err(_) => {}
            }
        }
        // Stand in for the device: consume at the real rate, discarding the sound.
        let (start, done) = standin.get_or_insert_with(|| (Instant::now(), 0));
        let due = (start.elapsed().as_secs_f64() * shared.rate as f64) as u64;
        while *done < due {
            let n = (due - *done).min(CHUNK as u64) as usize;
            link.engine.lock().unwrap().fill(&mut scratch[..n * ch], shared.now(), 0);
            *done += n as u64;
        }
    }
    drop(stream);
}

fn reopen(link: &Link, id: u64) -> Result<(cpal::Stream, String)> {
    let host = cpal::default_host();
    let Some(device) = host.default_output_device() else { bail!("no output device") };
    Ok((link.build(&device, id)?, device_name(&device)))
}

/// The usual speaker layout for a channel count, as Windows and FFmpeg have it.
fn default_mask(channels: u16) -> u64 {
    match channels {
        1 => 0x4,   // centre
        2 => 0x3,   // front left, right
        3 => 0x7,   // + centre
        4 => 0x33,  // quad: front and back pairs
        5 => 0x37,  // 5.0 (back)
        6 => 0x3f,  // 5.1 (back)
        7 => 0x13f, // 6.1: 5.1 + back centre
        8 => 0x63f, // 7.1: 5.1 + side pair
        n => (1u64 << n.min(63)) - 1,
    }
}

fn layout(channels: u16) -> Layout {
    if let Some(mask) = device_mask()
        && mask.count_ones() == channels as u32
    {
        return Layout { mask, from_device: true };
    }
    Layout { mask: default_mask(channels), from_device: false }
}

/// ALSA orders 5.1 and 7.1 as FL FR RL RR FC LFE (SL SR), not in mask-bit order; for each
/// device channel, which of ours goes there.
fn channel_map(host: cpal::HostId, channels: u16) -> Option<Vec<usize>> {
    let alsa = cfg!(target_os = "linux") && format!("{host:?}").eq_ignore_ascii_case("alsa");
    match channels {
        6 if alsa => Some(vec![0, 1, 4, 5, 2, 3]),
        8 if alsa => Some(vec![0, 1, 4, 5, 2, 3, 6, 7]),
        _ => None,
    }
}

/// The default device's channel mask from its mix format.
#[cfg(windows)]
fn device_mask() -> Option<u64> {
    use windows::Win32::Media::Audio::{IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEXTENSIBLE};
    use windows::Win32::Media::Audio::{eConsole, eRender};
    use windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE;
    use windows::Win32::System::Com::{
        CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    // On a thread of its own, so the caller's COM apartment is left alone.
    std::thread::spawn(|| {
        // SAFETY: COM calls on this thread, which initialises and uninitialises it; the
        // format is copied out (it may be unaligned) and freed as documented.
        unsafe {
            let init = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
            let mask = (|| -> windows::core::Result<Option<u64>> {
                let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
                let device = en.GetDefaultAudioEndpoint(eRender, eConsole)?;
                let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                let format = client.GetMixFormat()?;
                let w = std::ptr::read_unaligned(format);
                let mask = if u32::from(w.wFormatTag) == WAVE_FORMAT_EXTENSIBLE && w.cbSize >= 22 {
                    let ext = std::ptr::read_unaligned(format as *const WAVEFORMATEXTENSIBLE);
                    Some(ext.dwChannelMask as u64)
                } else {
                    None
                };
                CoTaskMemFree(Some(format as *const _));
                Ok(mask)
            })();
            if init {
                CoUninitialize();
            }
            mask.ok().flatten()
        }
    })
    .join()
    .ok()
    .flatten()
}

#[cfg(not(windows))]
fn device_mask() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_masks_match_channel_counts() {
        for n in 1..=8 {
            assert_eq!(default_mask(n).count_ones(), n as u32);
        }
    }

    /// Opens the real default device silently, if there is one: the rate and channels are
    /// sane and the clock advances. Run with `--ignored` where a device exists.
    #[test]
    #[ignore]
    fn real_device_clock_advances() {
        let opts = Options { volume: 0.0, muted: true, ..Default::default() };
        let Some(out) = crate::Output::open(opts).unwrap() else {
            eprintln!("no output device");
            return;
        };
        let (rate, ch) = (out.rate(), out.channels() as usize);
        eprintln!("device {:?}: {rate} Hz, {ch} channels, layout {:?}", out.device_name(), out.layout());
        assert!((8_000..=384_000).contains(&rate) && (1..=32).contains(&ch));
        // Silence, so nothing is heard even if muting failed.
        let silence = vec![0f32; rate as usize / 10 * ch];
        out.push(5.0, &silence);
        out.set_playing(true);
        std::thread::scope(|s| {
            s.spawn(|| {
                for i in 1..30 {
                    out.push(5.0 + i as f64 * 0.1, &silence);
                }
            });
            let start = Instant::now();
            let (mut first, mut last) = (None, 0.0);
            while start.elapsed() < Duration::from_secs(2) {
                if let Some(p) = out.position() {
                    assert!(p >= last, "went back: {p} < {last}");
                    first.get_or_insert((start.elapsed().as_secs_f64(), p));
                    last = p;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let (t0, p0) = first.expect("the clock never started");
            let (advanced, wall) = (last - p0, start.elapsed().as_secs_f64() - t0);
            eprintln!("clock {p0:.3} -> {last:.3} over {wall:.3} s; stats {:?}", out.stats());
            assert!((advanced - wall).abs() < 0.1, "clock moved {advanced} in {wall} s");
        });
    }
}
