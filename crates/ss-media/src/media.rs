//! Opening files (or bytes) with libavformat, and reading their packets.

use std::ffi::{CString, c_int};
use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::info::{
    Attachment, AudioInfo, Chapter, Colour, Disposition, DolbyVision, FieldOrder, HdrMetadata, MediaInfo, Rational,
    StreamInfo, StreamKind, SubtitleInfo, VideoInfo,
};
use crate::{ErrBuf, check, cstr, ffi, format, init, seconds};

/// An open file: its description, and the packets read from it in file order.
pub struct Media {
    pub(crate) raw: *mut ffi::ssm_media,
    info: MediaInfo,
    /// What [`Media::open_bytes`] reads from; FFmpeg keeps a pointer to it until closed.
    _data: Option<Box<[u8]>>,
}

// SAFETY: the format context belongs to this value alone, and FFmpeg's demuxers don't care
// which thread they run on, as long as it's one at a time (which &mut guarantees).
unsafe impl Send for Media {}

impl Media {
    /// Opens a file (or any URL FFmpeg can read), and reads enough of it to describe its
    /// streams. External subtitles open this way too (.srt, .ass, .vtt, .sup, VobSub's
    /// .idx), but see [`Media::open_subtitle_file`] for text in legacy encodings.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let url = CString::new(url_for(path)?).context("the path has a NUL in it")?;
        init();
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: a NUL-terminated URL and out-parameters.
        let code = unsafe { ffi::ssm_open(url.as_ptr(), &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("opening {}: {}", path.display(), err.message(code));
        }
        Ok(Self::wrap(raw, None))
    }

    /// Opens data held in memory, as FFmpeg would a file. `name_hint` (a file name) helps
    /// FFmpeg tell the format from its extension.
    pub fn open_bytes(data: Vec<u8>, name_hint: &str) -> Result<Self> {
        let data = data.into_boxed_slice();
        let name = CString::new(name_hint.replace('\0', "")).expect("NULs removed");
        init();
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: `data` lives in the returned value, which closes the context before
        // dropping it (see Drop); a NUL-terminated name; out-parameters.
        let code =
            unsafe { ffi::ssm_open_memory(data.as_ptr(), data.len(), name.as_ptr(), &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("opening {name_hint} (from memory): {}", err.message(code));
        }
        Ok(Self::wrap(raw, Some(data)))
    }

    /// Opens a text subtitle file (.srt, .ass, .ssa, .vtt, MicroDVD .sub...) whatever its
    /// encoding: it's detected (a BOM, else chardetng's guess), converted to UTF-8, and
    /// opened from memory. Many old .srt files are cp1252, cp1251 or Shift-JIS.
    pub fn open_text_subtitles(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let (text, encoding) = crate::text::decode_text(&bytes);
        log::debug!("{} is {}", path.display(), encoding.name());
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Self::open_bytes(text.into_bytes(), &name).with_context(|| format!("opening {}", path.display()))
    }

    /// Opens an external subtitle file the right way for its kind: binary ones (.sup,
    /// VobSub's .idx, or a .sub with an .idx beside it) directly, text through
    /// [`Media::open_text_subtitles`].
    pub fn open_subtitle_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        match ext.as_str() {
            "sup" | "idx" => Self::open(path),
            "sub" if path.with_extension("idx").is_file() => Self::open(path.with_extension("idx")),
            _ => Self::open_text_subtitles(path),
        }
    }

    fn wrap(raw: *mut ffi::ssm_media, data: Option<Box<[u8]>>) -> Self {
        let mut media = Self { raw, info: MediaInfo::default(), _data: data };
        media.info = media.describe();
        media
    }

    pub fn info(&self) -> &MediaInfo {
        &self.info
    }

    /// The stream FFmpeg thinks best of a kind (av_find_best_stream): for audio and
    /// subtitles, `related` (a video stream) helps pick one that goes with it.
    pub fn best_stream(&self, kind: StreamKind, related: Option<usize>) -> Option<usize> {
        let kind = match kind {
            StreamKind::Video => ffi::KIND_VIDEO,
            StreamKind::Audio => ffi::KIND_AUDIO,
            StreamKind::Subtitle => ffi::KIND_SUBTITLE,
            StreamKind::Other => return None,
        };
        let related = related.map_or(-1, |r| r as c_int);
        // SAFETY: our open context.
        let index = unsafe { ffi::ssm_best_stream(self.raw, kind, related) };
        usize::try_from(index).ok()
    }

    /// The next packet, of any stream, or None at the end.
    pub fn read_packet(&mut self) -> Result<Option<Packet>> {
        loop {
            let mut raw = std::ptr::null_mut();
            // SAFETY: our open context, and an out-parameter.
            let code = check(unsafe { ffi::ssm_read(self.raw, &mut raw) }, "reading a packet")?;
            match code {
                ffi::OK => return Ok(Some(Packet::wrap(raw))),
                ffi::EOF => return Ok(None),
                // Only network streams say "not yet".
                _ => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
    }

    /// Goes to the keyframe at or before `seconds` (on the file's timeline). Decoders must
    /// then be flushed, and frames before the exact time dropped by their pts.
    pub fn seek(&mut self, seconds: f64) -> Result<()> {
        let ts = (seconds * 1_000_000.0).round() as i64;
        // SAFETY: our open context.
        check(unsafe { ffi::ssm_seek(self.raw, ts) }, &format!("seeking to {seconds:.3} s"))?;
        Ok(())
    }

    fn describe(&self) -> MediaInfo {
        let mut m: ffi::ssm_media_info = ffi::zeroed();
        // SAFETY: our open context, and an out-parameter; its strings are FFmpeg's, static.
        unsafe { ffi::ssm_media_get_info(self.raw, &mut m) };
        let streams: Vec<StreamInfo> = (0..m.nb_streams).map(|i| self.stream(i)).collect();
        let attachments = (0..m.nb_streams).filter_map(|i| self.attachment(i)).collect();
        let chapters = (0..m.nb_chapters)
            .map(|i| {
                let mut c: ffi::ssm_chapter = ffi::zeroed();
                // SAFETY: an index in range; the title is copied while the context is open.
                unsafe {
                    ffi::ssm_chapter_get(self.raw, i, &mut c);
                    Chapter { start: c.start, end: c.end, title: cstr(c.title) }
                }
            })
            .collect();
        MediaInfo {
            duration: seconds(m.duration, 1, 1_000_000),
            start_time: seconds(m.start_time, 1, 1_000_000),
            // SAFETY: FFmpeg's static strings.
            format_name: unsafe { cstr(m.format_name) }.unwrap_or_default(),
            format_long_name: unsafe { cstr(m.format_long_name) }.unwrap_or_default(),
            bit_rate: u64::try_from(m.bit_rate).ok().filter(|&b| b > 0),
            title: self.metadata(-1, "title"),
            streams,
            chapters,
            attachments,
        }
    }

    fn metadata(&self, stream: c_int, key: &str) -> Option<String> {
        let key = CString::new(key).ok()?;
        // SAFETY: our open context; the value is copied at once.
        unsafe { cstr(ffi::ssm_metadata(self.raw, stream, key.as_ptr())) }.filter(|v| !v.is_empty())
    }

    fn attachment(&self, index: c_int) -> Option<Attachment> {
        let mut data = std::ptr::null();
        let mut len = 0;
        // SAFETY: our open context; the data is copied at once.
        let bytes = unsafe {
            if ffi::ssm_attachment(self.raw, index, &mut data, &mut len) == 0 {
                return None;
            }
            std::slice::from_raw_parts(data, len).to_vec()
        };
        Some(Attachment {
            stream: index as usize,
            filename: self.metadata(index, "filename"),
            mime: self.metadata(index, "mimetype"),
            data: bytes,
        })
    }

    fn stream(&self, index: c_int) -> StreamInfo {
        let mut s: ffi::ssm_stream_info = ffi::zeroed();
        // SAFETY: an index in range, and an out-parameter; strings are FFmpeg's, copied here.
        unsafe { ffi::ssm_stream_get_info(self.raw, index, &mut s) };
        let kind = match s.kind {
            ffi::KIND_VIDEO => StreamKind::Video,
            ffi::KIND_AUDIO => StreamKind::Audio,
            ffi::KIND_SUBTITLE => StreamKind::Subtitle,
            _ => StreamKind::Other,
        };
        let positive = |v: i32| u32::try_from(v).unwrap_or(0);
        let video = (kind == StreamKind::Video).then(|| {
            let desc = format::PixDesc::get(s.pix_fmt);
            VideoInfo {
                width: positive(s.width),
                height: positive(s.height),
                sample_aspect_ratio: Rational::new(s.sar_num, s.sar_den),
                avg_frame_rate: Rational::new(s.avg_rate_num, s.avg_rate_den),
                r_frame_rate: Rational::new(s.r_rate_num, s.r_rate_den),
                pixel_format: desc.as_ref().map(|d| d.name.to_string()),
                bit_depth: desc.as_ref().map(|d| d.depth()),
                chroma_subsampling: desc.as_ref().map(|d| d.chroma().to_string()),
                colour: Colour::from_ffmpeg(&s.colour),
                field_order: FieldOrder::from_ffmpeg(s.field_order),
                rotation: (s.has_rotation != 0).then_some(s.rotation),
                hdr: HdrMetadata::from_ffmpeg(&s.hdr),
                dolby_vision: (s.has_dovi != 0).then_some(DolbyVision {
                    profile: s.dovi_profile as u8,
                    level: s.dovi_level as u8,
                    rpu: s.dovi_rpu != 0,
                    enhancement_layer: s.dovi_el != 0,
                    base_layer: s.dovi_bl != 0,
                    compatibility_id: s.dovi_compat_id as u8,
                }),
                hdr10plus: s.has_hdr10plus != 0,
            }
        });
        let audio = (kind == StreamKind::Audio).then(|| AudioInfo {
            sample_rate: positive(s.sample_rate),
            channels: positive(s.channels),
            // SAFETY: NUL-terminated by the shim.
            channel_layout: unsafe { cstr(s.channel_layout.as_ptr()) }.unwrap_or_default(),
        });
        let subtitle = (kind == StreamKind::Subtitle).then(|| SubtitleInfo {
            bitmap: s.subtitle_bitmap != 0,
            text: s.subtitle_text != 0,
            width: positive(s.width),
            height: positive(s.height),
        });
        StreamInfo {
            index: index as usize,
            kind,
            // SAFETY: FFmpeg's static strings.
            codec: unsafe { cstr(s.codec_name) }.unwrap_or_default(),
            codec_long_name: unsafe { cstr(s.codec_long_name) }.unwrap_or_default(),
            profile: unsafe { cstr(s.profile_name) },
            language: self.metadata(index, "language").filter(|l| l != "und"),
            title: self.metadata(index, "title"),
            disposition: Disposition::from_bits(s.disposition),
            duration: seconds(s.duration, s.tb_num, s.tb_den),
            bit_rate: u64::try_from(s.bit_rate).ok().filter(|&b| b > 0),
            video,
            audio,
            subtitle,
        }
    }
}

impl Drop for Media {
    fn drop(&mut self) {
        // SAFETY: ours, closed once; `_data` is dropped after this.
        unsafe { ffi::ssm_close(self.raw) };
    }
}

/// What FFmpeg is given for a path. FFmpeg takes UTF-8 (on Windows too, where it converts
/// to UTF-16 itself), and reads "name:" as a protocol, so a path with a colon that isn't a
/// drive letter gets an explicit "file:".
pub(crate) fn url_for(path: &Path) -> Result<String> {
    #[cfg(unix)]
    let s = {
        use std::os::unix::ffi::OsStrExt;
        String::from_utf8_lossy(path.as_os_str().as_bytes()).into_owned()
    };
    #[cfg(not(unix))]
    let s = path.to_str().with_context(|| format!("{} isn't valid Unicode", path.display()))?.to_string();
    let drive = s.len() >= 2 && s.as_bytes()[1] == b':' && s.as_bytes()[0].is_ascii_alphabetic();
    let protocol =
        s.find(':').is_some_and(|i| s[..i].chars().all(|c| c.is_ascii_alphanumeric()) && s[i..].starts_with("://"));
    Ok(if s.contains(':') && !drive && !protocol { format!("file:{s}") } else { s })
}

/// A compressed packet of one stream, with its times. It owns FFmpeg's packet (which is
/// reference-counted, so moving it to another thread's decoder is cheap).
pub struct Packet {
    pub(crate) raw: *mut ffi::ssm_packet,
    /// The index of the stream it's from.
    pub stream: usize,
    /// Seconds, on the file's timeline.
    pub pts: Option<f64>,
    pub dts: Option<f64>,
    pub duration: Option<f64>,
    pub keyframe: bool,
    /// Bytes of data.
    pub size: usize,
}

// SAFETY: the packet's data is reference-counted with atomics, and only this value uses it.
unsafe impl Send for Packet {}

impl Packet {
    pub(crate) fn wrap(raw: *mut ffi::ssm_packet) -> Self {
        let mut p = ffi::ssm_packet_info::default();
        // SAFETY: a packet the shim just made.
        unsafe { ffi::ssm_packet_get_info(raw, &mut p) };
        Self {
            raw,
            stream: p.stream as usize,
            pts: seconds(p.pts, p.tb_num, p.tb_den),
            dts: seconds(p.dts, p.tb_num, p.tb_den),
            duration: seconds(p.duration, p.tb_num, p.tb_den).filter(|&d| d > 0.0),
            keyframe: p.key != 0,
            size: usize::try_from(p.size).unwrap_or(0),
        }
    }
}

impl Drop for Packet {
    fn drop(&mut self) {
        // SAFETY: ours, freed once.
        unsafe { ffi::ssm_packet_free(self.raw) };
    }
}

impl std::fmt::Debug for Packet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Packet")
            .field("stream", &self.stream)
            .field("pts", &self.pts)
            .field("dts", &self.dts)
            .field("duration", &self.duration)
            .field("keyframe", &self.keyframe)
            .field("size", &self.size)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_for_paths() {
        assert_eq!(url_for(Path::new("/videos/a.mkv")).unwrap(), "/videos/a.mkv");
        assert_eq!(url_for(Path::new("C:\\videos\\a.mkv")).unwrap(), "C:\\videos\\a.mkv");
        assert_eq!(url_for(Path::new("/videos/12:30 news.ts")).unwrap(), "file:/videos/12:30 news.ts");
        assert_eq!(url_for(Path::new("https://example.com/a.mp4")).unwrap(), "https://example.com/a.mp4");
    }

    #[test]
    fn opens_srt_from_memory() {
        let srt = "1\r\n00:00:01,000 --> 00:00:02,500\r\nHello\r\n\r\n2\r\n00:00:03,000 --> 00:00:04,000\r\nWorld\r\n";
        let mut media = Media::open_bytes(srt.as_bytes().to_vec(), "test.srt").unwrap();
        let info = media.info();
        assert_eq!(info.format_name, "srt");
        assert_eq!(info.streams.len(), 1);
        assert_eq!(info.streams[0].kind, StreamKind::Subtitle);
        assert_eq!(info.streams[0].codec, "subrip");
        assert!(info.streams[0].subtitle.as_ref().unwrap().text);
        let first = media.read_packet().unwrap().unwrap();
        assert_eq!(first.pts, Some(1.0));
        assert_eq!(first.duration, Some(1.5));
        assert!(media.read_packet().unwrap().is_some());
        assert!(media.read_packet().unwrap().is_none());
        media.seek(0.0).unwrap();
        assert_eq!(media.read_packet().unwrap().unwrap().pts, Some(1.0));
    }

    #[test]
    fn says_why_it_cant_open() {
        let e = Media::open("/nonexistent/sharpsight-test.mkv").err().unwrap();
        assert!(format!("{e:#}").contains("sharpsight-test.mkv"), "{e:#}");
        assert!(Media::open_bytes(vec![0; 64], "junk.bin").is_err());
    }
}
