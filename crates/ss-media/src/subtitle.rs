//! Subtitle decoding. FFmpeg turns every text format (SRT, WebVTT, mov_text...) into ASS
//! events, with a generated script header, so all text goes to libass; bitmap formats (PGS,
//! VobSub, DVB) come out as RGBA pictures.

use std::ffi::c_int;

use anyhow::{Context, Result, bail};

use crate::{ErrBuf, Media, Packet, StreamKind, check, cstr, ffi};

#[derive(Debug, Clone, PartialEq)]
pub enum SubEvent {
    /// An ASS event as FFmpeg gives it ("ReadOrder,Layer,Style,Name,MarginL,MarginR,
    /// MarginV,Effect,Text"), which is what libass's `ass_process_chunk` takes.
    Ass { start: f64, duration: Option<f64>, line: String },
    /// Pictures on a canvas `canvas` in size (the coordinate space of the rects).
    Bitmap { start: f64, end: Option<f64>, rects: Vec<BitmapRect>, canvas: (u32, u32) },
    /// The bitmaps shown before end here (PGS's empty display sets).
    Clear { at: f64 },
}

/// A picture, in straight (not premultiplied) RGBA, 4 bytes a pixel, rows tightly packed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitmapRect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

pub struct SubtitleDecoder {
    raw: *mut ffi::ssm_sdec,
    stream: usize,
    /// The canvas when the codec doesn't say: the stream's, else the video's.
    fallback_canvas: (u32, u32),
}

// SAFETY: the codec context belongs to this value alone, used one call at a time.
unsafe impl Send for SubtitleDecoder {}

impl SubtitleDecoder {
    pub fn new(media: &Media, stream: usize) -> Result<Self> {
        let info = media.info().streams.get(stream).with_context(|| format!("there's no stream {stream}"))?;
        if info.kind != StreamKind::Subtitle {
            bail!("stream {stream} isn't subtitles");
        }
        let own = info.subtitle.as_ref().map(|s| (s.width, s.height)).filter(|&(w, h)| w > 0 && h > 0);
        let video = media
            .best_stream(StreamKind::Video, None)
            .and_then(|v| media.info().streams[v].video.as_ref())
            .map(|v| (v.width, v.height))
            .filter(|&(w, h)| w > 0 && h > 0);
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: an open context, a stream index in range, and out-parameters.
        let code = unsafe { ffi::ssm_sdec_open(media.raw, stream as c_int, &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("opening the {} decoder: {}", info.codec, err.message(code));
        }
        Ok(Self { raw, stream, fallback_canvas: own.or(video).unwrap_or((0, 0)) })
    }

    /// The ASS script header (styles and all) for libass, for text subtitles.
    pub fn header(&self) -> Option<String> {
        let mut len = 0;
        // SAFETY: our decoder; the header is copied at once.
        let p = unsafe { ffi::ssm_sdec_header(self.raw, &mut len) };
        if p.is_null() || len <= 0 {
            return None;
        }
        // SAFETY: `len` bytes at `p`, owned by the codec context.
        let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, len as usize) };
        let bytes = bytes.split(|&b| b == 0).next().unwrap_or(bytes);
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Decodes a packet into events (often one; none while a bitmap format gathers its
    /// segments).
    pub fn decode(&mut self, packet: &Packet) -> Result<Vec<SubEvent>> {
        if packet.stream != self.stream {
            bail!("a packet of stream {} was sent to the decoder of stream {}", packet.stream, self.stream);
        }
        let mut s: ffi::ssm_sub_info = ffi::zeroed();
        // SAFETY: our decoder, a live packet, and an out-parameter.
        let got = check(unsafe { ffi::ssm_sdec_decode(self.raw, packet.raw, &mut s) }, "decoding subtitles")?;
        if got == 0 {
            return Ok(Vec::new());
        }
        let base = crate::seconds(s.pts, 1, 1_000_000).or(packet.pts).unwrap_or(0.0);
        let start = base + s.start_ms as f64 / 1000.0;
        let end = (s.end_ms != u32::MAX && s.end_ms > s.start_ms).then(|| base + s.end_ms as f64 / 1000.0);
        let canvas = if s.width > 0 && s.height > 0 { (s.width as u32, s.height as u32) } else { self.fallback_canvas };

        let mut events = Vec::new();
        let mut rects = Vec::new();
        for i in 0..s.nb_rects {
            let mut r: ffi::ssm_sub_rect = ffi::zeroed();
            // SAFETY: an index in range; what it points to lives until the next decode.
            unsafe { ffi::ssm_sdec_rect(self.raw, i, &mut r) };
            if r.bitmap != 0 {
                if r.w <= 0 || r.h <= 0 || r.data.is_null() || r.palette.is_null() {
                    continue;
                }
                let (w, h) = (r.w as usize, r.h as usize);
                // SAFETY: h rows of w indices, linesize apart, and a palette of nb_colors
                // (FFmpeg always allocates 256 entries).
                let rgba = unsafe {
                    let data = std::slice::from_raw_parts(r.data, (h - 1) * r.linesize as usize + w);
                    let palette = std::slice::from_raw_parts(r.palette, r.nb_colors.clamp(1, 256) as usize);
                    paletted_to_rgba(data, r.linesize as usize, w, h, palette)
                };
                rects.push(BitmapRect { x: r.x, y: r.y, w: w as u32, h: h as u32, rgba });
            } else {
                // SAFETY: NUL-terminated strings owned by the subtitle.
                let line = unsafe { cstr(r.ass) }.or_else(|| unsafe { cstr(r.text) }.map(|t| plain_to_ass(&t)));
                if let Some(line) = line {
                    let duration = end.map(|e| e - start).or(packet.duration);
                    events.push(SubEvent::Ass { start, duration, line });
                }
            }
        }
        if !rects.is_empty() {
            events.push(SubEvent::Bitmap { start, end, rects, canvas });
        } else if s.nb_rects == 0 {
            events.push(SubEvent::Clear { at: start });
        }
        Ok(events)
    }

    /// Drops what it holds, after a seek.
    pub fn flush(&mut self) {
        // SAFETY: our decoder.
        unsafe { ffi::ssm_sdec_flush(self.raw) };
    }
}

impl Drop for SubtitleDecoder {
    fn drop(&mut self) {
        // SAFETY: ours, closed once.
        unsafe { ffi::ssm_sdec_close(self.raw) };
    }
}

/// Indices into a palette of 0xAARRGGBB, to straight RGBA bytes. Indices past the
/// palette are transparent.
fn paletted_to_rgba(data: &[u8], linesize: usize, w: usize, h: usize, palette: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for &i in &data[y * linesize..y * linesize + w] {
            let c = palette.get(i as usize).copied().unwrap_or(0);
            out.extend_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8, (c >> 24) as u8]);
        }
    }
    out
}

/// Plain text as an ASS event (FFmpeg gives ASS for text formats; this is for any that
/// doesn't).
fn plain_to_ass(text: &str) -> String {
    let text = text.trim_end().replace("\r\n", "\\N").replace('\n', "\\N");
    format!("0,0,Default,,0,0,0,,{text}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn palettes_to_rgba() {
        // 2x2 with a row of padding: opaque red, half-transparent white, an index off the
        // end of the palette, and transparent.
        let data = [0, 1, 9, 2, 3, 9];
        let palette = [0xFFFF0000, 0x80FFFFFF, 0x00000000];
        let rgba = paletted_to_rgba(&data, 3, 2, 2, &palette);
        assert_eq!(rgba, [255, 0, 0, 255, 255, 255, 255, 128, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn plain_text_as_ass() {
        assert_eq!(plain_to_ass("one\ntwo\n"), "0,0,Default,,0,0,0,,one\\Ntwo");
    }

    #[test]
    fn srt_to_ass_events() {
        let srt = "1\n00:00:01,000 --> 00:00:02,500\n<i>Hello</i>\nthere\n\n2\n00:00:03,000 --> 00:00:04,000\nWorld\n";
        let mut media = Media::open_bytes(srt.as_bytes().to_vec(), "a.srt").unwrap();
        let mut dec = SubtitleDecoder::new(&media, 0).unwrap();
        let header = dec.header().unwrap();
        assert!(header.contains("[Script Info]") && header.contains("[Events]"), "{header}");
        let mut events = Vec::new();
        while let Some(p) = media.read_packet().unwrap() {
            events.extend(dec.decode(&p).unwrap());
        }
        assert_eq!(events.len(), 2);
        match &events[0] {
            SubEvent::Ass { start, duration, line } => {
                assert_eq!(*start, 1.0);
                assert_eq!(*duration, Some(1.5));
                assert!(line.ends_with("{\\i1}Hello{\\i0}\\Nthere"), "{line}");
                assert!(line.starts_with("0,0,Default,"), "{line}");
            }
            other => panic!("{other:?}"),
        }
    }
}
