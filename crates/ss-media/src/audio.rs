//! Audio decoding, resampled by swresample to what the output device takes.

use std::collections::VecDeque;
use std::ffi::c_int;

use anyhow::{Context, Result, bail};

use crate::{ErrBuf, Media, Packet, check, ffi};

/// The output device's format: interleaved f32 at this rate and channel count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioOutput {
    pub rate: u32,
    pub channels: u32,
}

/// Decoded audio, in the [`AudioOutput`] format.
#[derive(Debug, Clone, Default)]
pub struct AudioChunk {
    /// Seconds, of the first sample, on the file's timeline.
    pub pts: f64,
    /// Interleaved, `channels` values per sample.
    pub samples: Vec<f32>,
}

/// Decodes one audio stream to the output's format. With as many channels as the output,
/// they're kept as they are, in FFmpeg's order (WAVE's: FL FR FC LFE BL BR FLC FRC BC SL
/// SR); otherwise they're mixed to the output's usual layout (5.1 and 7.1 to stereo with
/// centre and surrounds at -3 dB and the LFE at -6 dB, scaled so it can't clip).
pub struct AudioDecoder {
    raw: *mut ffi::ssm_adec,
    stream: usize,
    output: AudioOutput,
    /// Chunks taken out to make room for a packet.
    queue: VecDeque<AudioChunk>,
    finished: bool,
}

// SAFETY: the codec and resampler belong to this value alone, used one call at a time.
unsafe impl Send for AudioDecoder {}

impl AudioDecoder {
    pub fn new(media: &Media, stream: usize, output: AudioOutput) -> Result<Self> {
        let info = media.info().streams.get(stream).with_context(|| format!("there's no stream {stream}"))?;
        if info.kind != crate::StreamKind::Audio {
            bail!("stream {stream} isn't audio");
        }
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: an open context, a stream index in range, and out-parameters.
        let code = unsafe {
            ffi::ssm_adec_open(
                media.raw,
                stream as c_int,
                output.rate as c_int,
                output.channels as c_int,
                &mut raw,
                err.ptr(),
                err.len(),
            )
        };
        if code < 0 {
            bail!("opening the {} decoder: {}", info.codec, err.message(code));
        }
        Ok(Self { raw, stream, output, queue: VecDeque::new(), finished: false })
    }

    pub fn output(&self) -> AudioOutput {
        self.output
    }

    pub fn send(&mut self, packet: &Packet) -> Result<()> {
        if packet.stream != self.stream {
            bail!("a packet of stream {} was sent to the decoder of stream {}", packet.stream, self.stream);
        }
        self.send_raw(packet.raw)
    }

    /// Tells it there are no more packets, so what it holds comes out.
    pub fn send_eof(&mut self) -> Result<()> {
        self.send_raw(std::ptr::null())
    }

    fn send_raw(&mut self, packet: *const ffi::ssm_packet) -> Result<()> {
        loop {
            // SAFETY: our decoder, and a live packet or null.
            let code = check(unsafe { ffi::ssm_adec_send(self.raw, packet) }, "decoding audio")?;
            if code != ffi::AGAIN {
                return Ok(());
            }
            // Full: take what's decoded, to hand out later.
            let mut took = false;
            while let Some(chunk) = self.decode()? {
                self.queue.push_back(chunk);
                took = true;
            }
            if !took {
                bail!("the audio decoder takes no more, and has nothing to give");
            }
        }
    }

    /// The next decoded chunk, or None if it needs more packets (or has finished: see
    /// [`AudioDecoder::finished`]).
    pub fn receive(&mut self) -> Result<Option<AudioChunk>> {
        if let Some(chunk) = self.queue.pop_front() {
            return Ok(Some(chunk));
        }
        self.decode()
    }

    fn decode(&mut self) -> Result<Option<AudioChunk>> {
        let mut c: ffi::ssm_audio_chunk = ffi::zeroed();
        // SAFETY: our decoder and an out-parameter.
        let code = check(unsafe { ffi::ssm_adec_receive(self.raw, &mut c) }, "decoding audio")?;
        if code != ffi::OK {
            self.finished = code == ffi::EOF;
            return Ok(None);
        }
        let n = c.frames.max(0) as usize * self.output.channels as usize;
        // SAFETY: the shim's buffer holds `frames` samples of every channel, until the next call.
        let samples = unsafe { std::slice::from_raw_parts(c.samples, n) }.to_vec();
        Ok(Some(AudioChunk { pts: c.pts, samples }))
    }

    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Drops what it holds, after a seek.
    pub fn flush(&mut self) {
        // SAFETY: our decoder.
        unsafe { ffi::ssm_adec_flush(self.raw) };
        self.queue.clear();
        self.finished = false;
    }
}

impl Drop for AudioDecoder {
    fn drop(&mut self) {
        // SAFETY: ours, closed once.
        unsafe { ffi::ssm_adec_close(self.raw) };
    }
}
