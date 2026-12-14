//! Bitstreaming on Windows: the default device opened in WASAPI exclusive mode, in the
//! IEC 61937 format of what's sent, so the bursts reach the receiver untouched (shared mode
//! would mix them). The engine renders as it does for PCM, only bit for bit; the device's
//! own position times the clock.
//!
//! Exclusive streams aren't reopened when the device goes away: the clock carries on (on
//! the wall's) and [`Output::lost`](crate::Output::lost) tells the player to go back to PCM.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED, AUDCLNT_SHAREMODE_EXCLUSIVE,
    AUDCLNT_STREAMFLAGS_EVENTCALLBACK, IAudioClient, IAudioClock, IAudioRenderClient, IMMDevice, IMMDeviceEnumerator,
    MMDeviceEnumerator, WAVEFORMATEX, WAVEFORMATEXTENSIBLE, WAVEFORMATEXTENSIBLE_0, eConsole, eRender,
};
use windows::Win32::Media::KernelStreaming::{
    KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_DIGITAL, KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_DIGITAL_PLUS,
    KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_MLP, KSDATAFORMAT_SUBTYPE_IEC61937_DTS, KSDATAFORMAT_SUBTYPE_IEC61937_DTS_HD,
    KSDATAFORMAT_SUBTYPE_PCM, WAVE_FORMAT_EXTENSIBLE,
};
use windows::Win32::System::Com::{CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize};
use windows::Win32::System::Threading::{
    AvRevertMmThreadCharacteristics, AvSetMmThreadCharacteristicsW, CreateEventW, WaitForSingleObject,
};
use windows::core::{GUID, w};

use crate::device::{Event, Opened};
use crate::engine::{CHUNK, Engine};
use crate::{BitstreamFormat, BitstreamKind, Core, Layout, Options, Shared};

fn subformat(kind: BitstreamKind) -> GUID {
    match kind {
        BitstreamKind::Ac3 => KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_DIGITAL,
        BitstreamKind::Eac3 => KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_DIGITAL_PLUS,
        BitstreamKind::Dts => KSDATAFORMAT_SUBTYPE_IEC61937_DTS,
        BitstreamKind::DtsHd => KSDATAFORMAT_SUBTYPE_IEC61937_DTS_HD,
        BitstreamKind::TrueHd => KSDATAFORMAT_SUBTYPE_IEC61937_DOLBY_MLP,
    }
}

/// 16-bit PCM carrying the bursts, labelled as what's in them (or, `pcm`, as plain PCM: for
/// testing on a device without a receiver).
fn wave_format(f: BitstreamFormat, pcm: bool) -> WAVEFORMATEXTENSIBLE {
    let block = f.channels * 2;
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_EXTENSIBLE as u16,
            nChannels: f.channels,
            nSamplesPerSec: f.rate,
            nAvgBytesPerSec: f.rate * block as u32,
            nBlockAlign: block,
            wBitsPerSample: 16,
            cbSize: 22,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: 16 },
        dwChannelMask: if f.channels == 8 { 0x63f } else { 0x3 },
        SubFormat: if pcm { KSDATAFORMAT_SUBTYPE_PCM } else { subformat(f.kind) },
    }
}

/// An exclusive stream, initialised and ready to start.
struct Stream {
    client: IAudioClient,
    render: IAudioRenderClient,
    clock: IAudioClock,
    event: HANDLE,
    frames: u32,
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: our client and event, released once.
        unsafe {
            let _ = self.client.Stop();
            let _ = CloseHandle(self.event);
        }
    }
}

/// Opens the default device exclusively in `f`'s format. Call on a COM (MTA) thread.
unsafe fn open_stream(f: BitstreamFormat, pcm: bool) -> Result<Stream> {
    // SAFETY (for the block): COM calls on an initialised thread, with a format that
    // outlives them.
    unsafe {
        let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let device: IMMDevice = en.GetDefaultAudioEndpoint(eRender, eConsole)?;
        let wfx = wave_format(f, pcm);
        let format = &wfx.Format as *const WAVEFORMATEX;
        let mut client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        let hr = client.IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, format, None);
        if hr.0 != 0 {
            bail!("the sound device doesn't take {:?} as a bitstream ({hr:?})", f.kind);
        }
        let mut period = 0i64;
        client.GetDevicePeriod(Some(&mut period), None)?;
        let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
        if let Err(e) = client.Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, flags, period, period, format, None) {
            if e.code() != AUDCLNT_E_BUFFER_SIZE_NOT_ALIGNED {
                return Err(anyhow!(e).context("opening the sound device for bitstreaming"));
            }
            // The period has to be a whole number of the device's own blocks: ask again
            // with the buffer it would have used, on a fresh client.
            let frames = client.GetBufferSize()?;
            period = (10_000_000.0 * frames as f64 / f.rate as f64).round() as i64;
            client = device.Activate(CLSCTX_ALL, None)?;
            client
                .Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, flags, period, period, format, None)
                .context("opening the sound device for bitstreaming")?;
        }
        let event = CreateEventW(None, false, false, None)?;
        let stream = Stream {
            render: client.GetService()?,
            clock: client.GetService()?,
            frames: client.GetBufferSize()?,
            event,
            client,
        };
        stream.client.SetEventHandle(stream.event)?;
        Ok(stream)
    }
}

/// How long to wait for the sound device to answer before giving up on it. A device locked
/// by another app (or wedged in its driver) can hang WASAPI's calls indefinitely, and the
/// threads waiting on them are ones the UI thread later joins: better to lose the sound
/// than the app, so every wait on one has a deadline and the stuck thread is left behind.
const OPEN_TIMEOUT: Duration = Duration::from_secs(5);

/// Whether the default device takes `f` exclusively, asked without opening it (so it can
/// be asked while another stream has the device).
pub(crate) fn supported(f: BitstreamFormat) -> Result<()> {
    if test_as_pcm() {
        return Ok(());
    }
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("bitstream-probe".into())
        .spawn(move || {
            // SAFETY: COM on this thread, initialised and uninitialised here; the format
            // outlives the call.
            let r = unsafe {
                let init = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
                let r = (|| -> Result<()> {
                    let en: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
                    let device: IMMDevice = en.GetDefaultAudioEndpoint(eRender, eConsole)?;
                    let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
                    let wfx = wave_format(f, false);
                    let hr = client.IsFormatSupported(AUDCLNT_SHAREMODE_EXCLUSIVE, &wfx.Format, None);
                    if hr.0 != 0 {
                        bail!("the sound device doesn't take {:?} as a bitstream ({hr:?})", f.kind);
                    }
                    Ok(())
                })();
                if init {
                    CoUninitialize();
                }
                r
            };
            let _ = tx.send(r);
        })
        .context("starting the bitstream probe")?;
    rx.recv_timeout(OPEN_TIMEOUT)
        .map_err(|_| anyhow!("the sound device did not answer in time (locked?); decoding instead"))?
}

/// Join `thread`, but no longer than [`OPEN_TIMEOUT`]: a thread stuck in a wedged sound
/// driver's COM call is abandoned (detached) rather than taken down with the caller.
fn join_within(thread: std::thread::JoinHandle<()>, done: &Receiver<()>) {
    if done.recv_timeout(OPEN_TIMEOUT).is_err() {
        log::warn!("a sound thread is stuck in the sound driver; leaving it behind");
        std::mem::forget(thread);
    }
}

pub(crate) fn open(opts: &Options, f: BitstreamFormat) -> Result<Opened> {
    // Testing without a receiver: muted, so only silence goes out.
    open_as(opts, f, test_as_pcm() && opts.muted)
}

/// SHARPSIGHT_TEST_BITSTREAM_AS_PCM=1: bitstreams go out labelled as plain PCM, which any
/// device takes, to try the whole path on one without a receiver. Only while muted.
fn test_as_pcm() -> bool {
    std::env::var_os("SHARPSIGHT_TEST_BITSTREAM_AS_PCM").is_some_and(|v| v == "1")
}

fn open_as(opts: &Options, f: BitstreamFormat, pcm: bool) -> Result<Opened> {
    let (core, engine) = Core::new(f.rate, f.channels, opts, None, true)?;
    let shared = core.shared.clone();
    let (tx, rx) = mpsc::channel();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<()>>(1);
    let (done_tx, done_rx) = mpsc::channel();
    let thread = std::thread::Builder::new()
        .name("audio-bitstream".into())
        .spawn(move || {
            // SAFETY: COM on this thread, initialised and uninitialised here.
            let init = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.is_ok();
            // SAFETY: on the COM thread.
            match unsafe { open_stream(f, pcm) } {
                Ok(stream) => {
                    let _ = ready_tx.send(Ok(()));
                    run(stream, engine, &shared, &rx);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
            if init {
                // SAFETY: balances the CoInitializeEx above.
                unsafe { CoUninitialize() };
            }
            let _ = done_tx.send(());
        })
        .context("starting the bitstream thread")?;
    // A device locked by another app can sit inside `Initialize` forever: don't wait on it.
    match ready_rx.recv_timeout(OPEN_TIMEOUT) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            join_within(thread, &done_rx);
            return Err(e);
        }
        Err(RecvTimeoutError::Timeout) => {
            log::warn!("the sound device did not answer in time (locked?); not bitstreaming");
            std::mem::forget(thread);
            bail!("the sound device did not answer in time (locked?)");
        }
        Err(RecvTimeoutError::Disconnected) => {
            join_within(thread, &done_rx);
            bail!("the bitstream thread stopped");
        }
    }
    let name = crate::device::default_name();
    log::info!("bitstreaming {:?} to {name} at {} Hz, {} channels (exclusive)", f.kind, f.rate, f.channels);
    Ok(Opened {
        core,
        layout: Layout { mask: if f.channels == 8 { 0x63f } else { 0x3 }, from_device: false },
        name: Arc::new(Mutex::new(name)),
        supervisor: (tx, thread, Mutex::new(done_rx)),
    })
}

/// Fills the device's buffer every time it asks, till told to stop or the device goes.
fn run(stream: Stream, mut engine: Engine, shared: &Arc<Shared>, events: &Receiver<Event>) {
    let ch = shared.channels as usize;
    let rate = shared.rate as f64;
    let frames = stream.frames as usize;
    let mut task = 0u32;
    // SAFETY: a plain thread setting, reverted below.
    let mmcss = unsafe { AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut task) }.ok();
    // SAFETY (for the block): our stream's COM objects, on their thread; each buffer is
    // `frames` frames of `ch` 16-bit samples, written and released before the next.
    let failed = unsafe {
        (|| -> windows::core::Result<()> {
            // Silence first, so the device has something while the first callback runs.
            stream.render.GetBuffer(stream.frames)?;
            stream.render.ReleaseBuffer(stream.frames, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)?;
            let mut written = stream.frames as u64;
            let freq = stream.clock.GetFrequency()? as f64;
            stream.client.Start()?;
            loop {
                match events.try_recv() {
                    Ok(Event::Stop) | Err(TryRecvError::Disconnected) => return Ok(()),
                    Ok(Event::Lost(_)) | Err(TryRecvError::Empty) => {}
                }
                if WaitForSingleObject(stream.event, 500) != WAIT_OBJECT_0 {
                    // Stalled (a device that stops asking): treat it as gone.
                    return Err(windows::core::Error::new(windows::core::HRESULT(0x8889_0004u32 as i32), "stalled"));
                }
                let data = stream.render.GetBuffer(stream.frames)?;
                let out = std::slice::from_raw_parts_mut(data as *mut i16, frames * ch);
                // When this buffer's first frame will be heard: after what's written and
                // not yet played.
                let mut pos = 0u64;
                stream.clock.GetPosition(&mut pos, None)?;
                let ahead = written as f64 / rate - pos as f64 / freq;
                engine.fill(out, shared.now(), (ahead.max(0.0) * 1e9) as i64);
                stream.render.ReleaseBuffer(stream.frames, 0)?;
                written += stream.frames as u64;
            }
        })()
        .err()
    };
    if let Some(h) = mmcss {
        // SAFETY: the handle AvSetMmThreadCharacteristicsW gave.
        let _ = unsafe { AvRevertMmThreadCharacteristics(h) };
    }
    drop(stream);
    let Some(e) = failed else { return };
    log::warn!("bitstreaming stopped: {e}");
    shared.lost.store(true, Ordering::Relaxed);
    stand_in(&mut engine, shared, events);
}

/// Consumes at the real rate, discarding the sound, so the clock (and the decoder) carry
/// on until the player switches back to PCM.
fn stand_in(engine: &mut Engine, shared: &Shared, events: &Receiver<Event>) {
    let ch = shared.channels as usize;
    let mut scratch = vec![0i16; CHUNK * ch];
    let (start, mut done) = (Instant::now(), 0u64);
    loop {
        match events.recv_timeout(Duration::from_millis(10)) {
            Ok(Event::Stop) | Err(RecvTimeoutError::Disconnected) => return,
            Ok(Event::Lost(_)) | Err(RecvTimeoutError::Timeout) => {}
        }
        let due = (start.elapsed().as_secs_f64() * shared.rate as f64) as u64;
        while done < due {
            let n = (due - done).min(CHUNK as u64) as usize;
            engine.fill(&mut scratch[..n * ch], shared.now(), 0);
            done += n as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exclusive stream's loop and clock, on a real device, as plain 16-bit PCM (any
    /// device takes that, receiver or not): silence only, muted. It has the default device
    /// to itself for two seconds. Run with `--ignored`.
    #[test]
    #[ignore]
    fn exclusive_stream_runs_and_times_the_clock() {
        let f = BitstreamFormat { kind: BitstreamKind::Ac3, rate: 48_000, channels: 2 };
        let opts = Options { volume: 0.0, muted: true, ..Default::default() };
        let Opened { core, supervisor: (tx, thread, done), .. } = open_as(&opts, f, true).unwrap();
        let silence = vec![0f32; 4800 * 2];
        core.push(5.0, &silence);
        core.shared.playing.store(true, Ordering::Relaxed);
        std::thread::scope(|s| {
            s.spawn(|| {
                for i in 1..25 {
                    core.push(5.0 + i as f64 * 0.1, &silence);
                }
            });
            let start = Instant::now();
            let (mut first, mut last) = (None, 0.0);
            while start.elapsed() < Duration::from_secs(2) {
                if let Some(p) = core.position_at(core.shared.now()) {
                    assert!(p >= last, "went back: {p} < {last}");
                    first.get_or_insert((start.elapsed().as_secs_f64(), p));
                    last = p;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let (t0, p0) = first.expect("the clock never started");
            let (advanced, wall) = (last - p0, start.elapsed().as_secs_f64() - t0);
            eprintln!(
                "clock {p0:.3} -> {last:.3} over {wall:.3} s; latency {:.1} ms; {:?}",
                core.shared.latency_ns.load(Ordering::Relaxed) as f64 / 1e6,
                core.stats()
            );
            assert!((advanced - wall).abs() < 0.05, "clock moved {advanced} in {wall} s");
            assert!(!core.shared.lost.load(Ordering::Relaxed));
        });
        let _ = tx.send(Event::Stop);
        done.lock().unwrap().recv_timeout(Duration::from_secs(5)).expect("the bitstream thread stopped");
        thread.join().unwrap();
    }
}
