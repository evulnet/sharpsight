//! Bitstreaming: Dolby and DTS audio sent undecoded to a receiver, wrapped in IEC 61937
//! bursts (by FFmpeg's spdif muxer) that travel over S/PDIF or HDMI as if they were 16-bit
//! PCM. The receiver decodes them, Atmos and DTS:X included.

use std::ffi::c_int;

use anyhow::{Context, Result, bail};

use crate::{ErrBuf, Media, Packet, StreamInfo, StreamKind, check, ffi};

/// What's sent, as the output device has to be told it (Windows has a format for each).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitstreamCodec {
    /// Dolby Digital (AC-3).
    Ac3,
    /// Dolby Digital Plus (E-AC-3), Atmos in it included.
    Eac3,
    /// DTS's core (from any DTS, DTS-HD's included).
    Dts,
    /// DTS-HD High Resolution or Master Audio, DTS:X in it included.
    DtsHd,
    /// Dolby TrueHD, Atmos in it included.
    TrueHd,
}

/// A way of bitstreaming a stream: what, and the PCM format the bursts go out as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bitstream {
    pub codec: BitstreamCodec,
    /// Of the 16-bit PCM carrying the bursts.
    pub rate: u32,
    pub channels: u32,
}

/// DTS-HD's IEC 958 rate: 192 kHz on 8 channels (HDMI's high bit rate audio).
const DTSHD_RATE: c_int = 768_000;

impl Bitstream {
    /// The ways to send this stream, best first: DTS-HD and then its core, for a device
    /// that only takes the core. Empty if it's not something receivers decode.
    pub fn options(info: &StreamInfo) -> Vec<Bitstream> {
        let Some(audio) = info.audio.as_ref().filter(|_| info.kind == StreamKind::Audio) else { return vec![] };
        let rate = audio.sample_rate;
        if rate == 0 {
            return vec![];
        }
        // 44.1 kHz's family, for the formats that go at four times the rate.
        let hd = if rate % 11_025 == 0 { 176_400 } else { 192_000 };
        let b = |codec, rate, channels| Bitstream { codec, rate, channels };
        match info.codec.as_str() {
            "ac3" => vec![b(BitstreamCodec::Ac3, rate, 2)],
            "eac3" => vec![b(BitstreamCodec::Eac3, rate * 4, 2)],
            "truehd" => vec![b(BitstreamCodec::TrueHd, hd, 8)],
            "dts" => {
                let core = b(BitstreamCodec::Dts, rate.min(48_000), 2);
                let is_hd = info.profile.as_deref().is_some_and(|p| p.starts_with("DTS-HD"));
                if is_hd { vec![b(BitstreamCodec::DtsHd, 192_000, 8), core] } else { vec![core] }
            }
            _ => vec![],
        }
    }

    /// For the readout: "Dolby TrueHD".
    pub fn name(&self) -> &'static str {
        match self.codec {
            BitstreamCodec::Ac3 => "Dolby Digital",
            BitstreamCodec::Eac3 => "Dolby Digital Plus",
            BitstreamCodec::Dts => "DTS",
            BitstreamCodec::DtsHd => "DTS-HD",
            BitstreamCodec::TrueHd => "Dolby TrueHD",
        }
    }
}

/// Wraps one audio stream's packets in IEC 61937 bursts.
pub struct Spdif {
    raw: *mut ffi::ssm_spdif,
    stream: usize,
    format: Bitstream,
}

// SAFETY: the muxer belongs to this value alone, used one call at a time.
unsafe impl Send for Spdif {}

impl Spdif {
    pub fn new(media: &Media, stream: usize, format: Bitstream) -> Result<Self> {
        let info = media.info().streams.get(stream).with_context(|| format!("there's no stream {stream}"))?;
        if !Bitstream::options(info).contains(&format) {
            bail!("stream {stream} ({}) can't be sent as {format:?}", info.codec);
        }
        let dtshd = if format.codec == BitstreamCodec::DtsHd { DTSHD_RATE } else { 0 };
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: an open context, a stream index in range, and out-parameters.
        let code = unsafe { ffi::ssm_spdif_open(media.raw, stream as c_int, dtshd, &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("bitstreaming {}: {}", info.codec, err.message(code));
        }
        Ok(Self { raw, stream, format })
    }

    pub fn format(&self) -> Bitstream {
        self.format
    }

    /// The bursts a packet makes, as little-endian 16-bit samples' bytes: often none
    /// (TrueHD gathers 24 packets to a burst), sometimes several packets' worth at once.
    pub fn wrap(&mut self, packet: &Packet) -> Result<&[u8]> {
        if packet.stream != self.stream {
            bail!("a packet of stream {} was sent to the bitstreamer of stream {}", packet.stream, self.stream);
        }
        let (mut data, mut len) = (std::ptr::null(), 0);
        // SAFETY: ours, a live packet and out-parameters.
        check(unsafe { ffi::ssm_spdif_write(self.raw, packet.raw, &mut data, &mut len) }, "bitstreaming")?;
        if data.is_null() || len <= 0 {
            return Ok(&[]);
        }
        // SAFETY: the shim's buffer holds `len` bytes, until the next call.
        Ok(unsafe { std::slice::from_raw_parts(data, len as usize) })
    }
}

impl Drop for Spdif {
    fn drop(&mut self) {
        // SAFETY: ours, closed once.
        unsafe { ffi::ssm_spdif_close(self.raw) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    /// A few seconds of generated sound in `codec`, made by the ffmpeg command, or None
    /// where there isn't one.
    fn clip(codec: &str, ext: &str, extra: &[&str]) -> Option<PathBuf> {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/test-bitstream");
        std::fs::create_dir_all(&dir).ok()?;
        let path = dir.join(format!("{codec}.{ext}"));
        let ok = Command::new("ffmpeg")
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2"])
            .args(["-af", "pan=5.1|c0=c0|c1=c0|c2=c0|c3=c0|c4=c0|c5=c0", "-c:a", codec])
            .args(extra)
            .arg(&path)
            .status()
            .is_ok_and(|s| s.success());
        if !ok {
            eprintln!("no ffmpeg (or no {codec} encoder): skipped");
        }
        ok.then_some(path)
    }

    /// Wraps every packet, and checks each burst's preamble: the sync words, the data type
    /// (`types`, in Pc's low 7 bits) and that bursts come every `period` bytes.
    fn bursts(path: &Path, want: BitstreamCodec, types: &[u16], period: usize) {
        let mut media = Media::open(path).unwrap();
        let stream = media.info().streams.iter().position(|s| s.kind == StreamKind::Audio).unwrap();
        let info = &media.info().streams[stream];
        let format = Bitstream::options(info)[0];
        assert_eq!(format.codec, want, "{info:?}");
        let mut spdif = Spdif::new(&media, stream, format).unwrap();
        let mut out = Vec::new();
        while let Some(p) = media.read_packet().unwrap() {
            if p.stream == stream {
                out.extend_from_slice(spdif.wrap(&p).unwrap());
            }
        }
        assert!(out.len() >= period * 10, "{} bytes", out.len());
        assert_eq!(out.len() % (format.channels as usize * 2), 0);
        let word = |i: usize| u16::from_le_bytes([out[i], out[i + 1]]);
        let mut at = 0;
        let mut n = 0;
        while at + 8 <= out.len() {
            assert_eq!((word(at), word(at + 2)), (0xF872, 0x4E1F), "burst {n} at byte {at}");
            assert!(types.contains(&(word(at + 4) & 0x7f)), "type {:#x}", word(at + 4));
            at += period;
            n += 1;
        }
        assert_eq!(at, out.len(), "the bursts don't tile the output");
        eprintln!("{want:?}: {n} bursts at {} Hz, {} channels", format.rate, format.channels);
    }

    #[test]
    fn dolby_digital() {
        // One burst per 1536-sample frame: 1536 frames of 2 x 16 bits. Type 1 is AC-3.
        if let Some(p) = clip("ac3", "ac3", &[]) {
            bursts(&p, BitstreamCodec::Ac3, &[1], 1536 * 4);
        }
    }

    #[test]
    fn dolby_digital_plus() {
        // At four times the rate: 6144 frames of 2 x 16 bits a burst. Type 21 is E-AC-3.
        if let Some(p) = clip("eac3", "eac3", &[]) {
            bursts(&p, BitstreamCodec::Eac3, &[21], 6144 * 4);
        }
    }

    #[test]
    fn truehd() {
        // A MAT frame of 24 access units (20 ms) a burst, 8 x 16 bits at 192 kHz. Type 22.
        if let Some(p) = clip("truehd", "mka", &["-strict", "-2"]) {
            bursts(&p, BitstreamCodec::TrueHd, &[22], 61_440);
        }
    }

    #[test]
    fn dts() {
        // 512-sample frames: 512 frames of 2 x 16 bits a burst. Type 11 is DTS type I.
        if let Some(p) = clip("dca", "dts", &["-strict", "-2"]) {
            bursts(&p, BitstreamCodec::Dts, &[11], 512 * 4);
        }
    }
}
