//! Where decoded pictures come from, as the engine takes them: on the GPU (NVDEC's CUDA
//! memory) or in host memory (decoded on the CPU), with what's needed to convert them.

use std::any::Any;

use anyhow::Result;
use sharpsight_cuda::kernels::{ChromaLocation, Colours, Primaries, Transfer, YuvMatrix};

/// How a picture's samples are laid out and what they mean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    pub width: u32,
    pub height: u32,
    /// Bytes a sample: 1, or 2 for 9 to 16 bits.
    pub bytes: u32,
    pub bits: u32,
    pub msb_aligned: bool,
    pub chroma_shift: (u32, u32),
    pub interleaved: bool,
    pub matrix: YuvMatrix,
    pub full_range: bool,
    pub chroma_location: ChromaLocation,
    pub colours: Colours,
}

impl Layout {
    /// The planes' sizes: (bytes a row, rows), luma first.
    pub fn plane_sizes(&self) -> Vec<(usize, usize)> {
        let (sx, sy) = self.chroma_shift;
        let cw = self.width.div_ceil(1 << sx) as usize;
        let ch = self.height.div_ceil(1 << sy) as usize;
        let b = self.bytes as usize;
        let luma = (self.width as usize * b, self.height as usize);
        if self.interleaved { vec![luma, (cw * 2 * b, ch)] } else { vec![luma, (cw * b, ch), (cw * b, ch)] }
    }

    /// "4:2:0 10-bit".
    pub fn describe(&self) -> String {
        let chroma = match self.chroma_shift {
            (1, 1) => "4:2:0",
            (1, 0) => "4:2:2",
            (0, 0) => "4:4:4",
            (2, 0) => "4:1:1",
            _ => "subsampled",
        };
        format!("{chroma} {}-bit", self.bits)
    }
}

/// Where a picture's planes are.
pub enum Planes {
    /// In CUDA memory (device pointers), as NVDEC left them.
    Cuda { ptrs: Vec<u64>, pitches: Vec<usize> },
    /// In host memory.
    Host { ptrs: Vec<*const u8>, pitches: Vec<usize> },
}

pub use sharpsight_media::DecodePath;

/// A decoded picture, holding its memory until dropped.
pub struct Picture {
    pub pts: f64,
    pub layout: Layout,
    pub planes: Planes,
    pub interlaced: bool,
    pub top_field_first: bool,
    _keep: Box<dyn Any + Send>,
}

// SAFETY: the plane pointers are into memory `_keep` owns, which is Send.
unsafe impl Send for Picture {}

impl Picture {
    pub fn new(pts: f64, layout: Layout, planes: Planes, keep: Box<dyn Any + Send>) -> Self {
        Self { pts, layout, planes, interlaced: false, top_field_first: true, _keep: keep }
    }
}

/// What a source knows about its video.
#[derive(Debug, Clone)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    /// Width over height as it's meant to be shown (with the pixels' aspect ratio).
    pub aspect: f64,
    /// Quarter turns clockwise to show it upright (0 to 3), from the file's display matrix:
    /// phones' portrait video is often stored on its side.
    pub turns: u32,
    pub fps: f64,
    pub duration: Option<f64>,
    /// "H.264 (High)".
    pub codec: String,
    /// FFmpeg's short name for it: "h264".
    pub codec_name: String,
    /// The video's bits for each pixel of each frame, from its bitrate (or, where the file
    /// doesn't give that, the file's less its other streams').
    pub bits_per_pixel: Option<f64>,
}

pub enum Next {
    Picture(Picture),
    /// Nothing yet (the file's being read); ask again.
    Wait,
    End,
}

pub trait Source: Send {
    fn info(&self) -> VideoInfo;
    fn next(&mut self) -> Result<Next>;
    /// Continue from the picture at or just after `secs`.
    fn seek(&mut self, secs: f64) -> Result<()>;
    /// How it's decoding, now.
    fn path(&self) -> DecodePath;
}

/// The in-process FFmpeg decoder: NVDEC for whatever it takes, the CPU for the rest.
pub mod ffmpeg {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use anyhow::{Context, bail};
    use sharpsight_media::{
        ChromaLocation as MediaChroma, CudaContext, Media, Memory, StreamKind, VideoDecoder, VideoDecoderOptions,
        VideoFrame,
    };

    use super::*;
    use crate::demux::{Demuxer, Item, Role, StreamReader};

    pub struct FfmpegSource {
        demuxer: Arc<Demuxer>,
        reader: StreamReader,
        decoder: VideoDecoder,
        info: VideoInfo,
        stream: usize,
        /// The file's first timestamp: positions are from it.
        start: f64,
        serial: u64,
        /// After a seek, frames before this (file time) are dropped.
        drop_before: Option<f64>,
        /// The latest frame dropped for `drop_before`: shown if the file ends first (a seek
        /// past the last frame), rather than nothing.
        dropped: Option<VideoFrame>,
        /// After our own seek, how far before its target the next try would read from, if
        /// the first picture's later than it (the file's seeking landed short): (target,
        /// seconds back).
        overshoot: Option<(f64, f64)>,
        eof_sent: bool,
        /// The last frame's time and duration, for frames without one.
        last_pts: Option<f64>,
        /// The stream's HDR metadata, for frames that don't carry their own.
        hdr: sharpsight_media::HdrMetadata,
    }

    fn chroma(c: MediaChroma) -> ChromaLocation {
        match c {
            MediaChroma::Unspecified | MediaChroma::Left => ChromaLocation::Left,
            MediaChroma::Center => ChromaLocation::Center,
            MediaChroma::TopLeft => ChromaLocation::TopLeft,
            MediaChroma::Top => ChromaLocation::Top,
            MediaChroma::BottomLeft => ChromaLocation::BottomLeft,
            MediaChroma::Bottom => ChromaLocation::Bottom,
        }
    }

    /// How bright HDR gets, nits: the content's measured peak (MaxCLL) where it's given and
    /// below the mastering display's, else the mastering display's; else HDR10's usual 1000.
    fn hdr_peak(h: &sharpsight_media::HdrMetadata) -> f32 {
        let mastering = h.mastering.and_then(|m| m.luminance).map(|l| l.1).filter(|&l| l > 0.0);
        let cll = h.light_level.map(|l| f64::from(l.max_cll)).filter(|&l| l > 0.0);
        let peak = match (cll, mastering) {
            (Some(c), Some(m)) => c.min(m),
            (Some(p), None) | (None, Some(p)) => p,
            (None, None) => 1000.0,
        };
        peak.clamp(100.0, 10000.0) as f32
    }

    /// The end of `stream`'s last packets, found by seeking near the end of the file; then
    /// back to the start.
    fn last_time(media: &mut Media, stream: usize) -> Option<f64> {
        media.seek(f64::from(u32::MAX)).ok()?;
        let mut end: Option<f64> = None;
        for _ in 0..5000 {
            match media.read_packet() {
                Ok(Some(p)) if p.stream == stream => {
                    if let Some(t) = p.pts.or(p.dts) {
                        let e = t + p.duration.unwrap_or(0.0);
                        end = Some(end.map_or(e, |x| x.max(e)));
                    }
                }
                Ok(Some(_)) => {}
                _ => break,
            }
        }
        let back = media.info().start_time.unwrap_or(0.0);
        if let Err(e) = media.seek(back) {
            log::warn!("rewinding after finding the length: {e:#}");
        }
        log::debug!("the file doesn't give its length; its video ends at {end:?}");
        end
    }

    impl FfmpegSource {
        /// Opens `path`'s best video stream, decoding on the GPU if there's one to use.
        /// Returns the demuxer too, for the audio and subtitles: their streams are all
        /// queued, passively till something plays them.
        pub fn open(path: &Path) -> Result<(Self, Arc<Demuxer>)> {
            let mut media = Media::open(path)?;
            let Some(stream) = media.best_stream(StreamKind::Video, None) else { bail!("there's no video in it") };
            let si = media.info().streams[stream].clone();
            let vi = si.video.clone().context("the video stream has no picture size")?;
            let mut opts = VideoDecoderOptions::default();
            if cfg!(target_os = "macos") {
                // VideoToolbox won't set up for interlaced H.264 (FFmpeg only says its
                // set-up failed); the CPU decodes it easily.
                if si.codec == "h264" && vi.field_order.interlaced() {
                    opts.no_gpu_reason = Some("Macs' video decoder doesn't take interlaced H.264".into());
                } else {
                    opts.videotoolbox = true;
                }
            } else {
                match sharpsight_cuda::Cuda::get() {
                    Ok(cuda) => opts.cuda_context = Some(CudaContext(cuda.context())),
                    Err(e) => opts.no_gpu_reason = Some(format!("{e:#}")),
                }
            }
            let decoder = VideoDecoder::new(&media, stream, &opts)?;
            let fps = [vi.avg_frame_rate, vi.r_frame_rate]
                .iter()
                .find(|r| r.num > 0 && r.den > 0)
                .map_or(25.0, |r| r.num as f64 / r.den as f64);
            let sar = vi.sample_aspect_ratio;
            let sar = if sar.num > 0 && sar.den > 0 { sar.num as f64 / sar.den as f64 } else { 1.0 };
            let codec = match &si.profile {
                Some(p) => format!("{} ({p})", si.codec_long_name),
                None => si.codec_long_name.clone(),
            };
            let start = media.info().start_time.unwrap_or(0.0);
            // 2^32 ms and beyond is a wrapped timestamp, not a length.
            let sane = |d: &f64| d.is_finite() && *d > 0.0 && *d < 4_294_967.0;
            let duration = media.info().duration.or(si.duration).filter(sane).or_else(|| {
                // The container doesn't say: from the last video packets.
                let end = last_time(&mut media, stream);
                end.map(|e| e - start).filter(sane)
            });
            let bits = si.bit_rate.or_else(|| {
                let all = media.info().bit_rate?;
                let others: u64 =
                    media.info().streams.iter().filter(|s| s.index != stream).filter_map(|s| s.bit_rate).sum();
                all.checked_sub(others).filter(|&b| b > 0)
            });
            let pixels = vi.width as f64 * vi.height as f64 * fps;
            let bits_per_pixel = bits.map(|b| b as f64 / pixels).filter(|b| b.is_finite());
            let info = VideoInfo {
                width: vi.width,
                height: vi.height,
                aspect: vi.width as f64 * sar / vi.height.max(1) as f64,
                turns: vi.rotation.map_or(0, quarter_turns),
                fps,
                duration,
                codec,
                codec_name: si.codec.clone(),
                bits_per_pixel,
            };
            let mut streams = vec![(stream, Role::Active)];
            streams.extend(
                media
                    .info()
                    .streams
                    .iter()
                    .filter(|s| matches!(s.kind, StreamKind::Audio | StreamKind::Subtitle))
                    .map(|s| (s.index, Role::Passive)),
            );
            let demuxer = Arc::new(Demuxer::start(media, &streams));
            let reader = demuxer.reader(stream);
            let s = Self {
                demuxer: demuxer.clone(),
                reader,
                decoder,
                info,
                stream,
                start,
                serial: 0,
                drop_before: None,
                dropped: None,
                overshoot: None,
                eof_sent: false,
                last_pts: None,
                hdr: vi.hdr,
            };
            Ok((s, demuxer))
        }

        /// The video stream's index.
        pub fn stream(&self) -> usize {
            self.stream
        }

        /// The file's first timestamp (file time), which positions count from.
        pub fn start_time(&self) -> f64 {
            self.start
        }

        fn picture(&mut self, f: VideoFrame) -> Result<Picture> {
            let frame_time = 1.0 / self.info.fps.max(1.0);
            let pts = f.pts.or(self.last_pts.map(|p| p + f.duration.unwrap_or(frame_time))).unwrap_or(self.start);
            self.last_pts = Some(pts);
            Ok(picture(f, pts - self.start, &self.hdr))
        }
    }

    /// A decoded frame as a picture at `pts` (from the file's start); `hdr`, the stream's
    /// HDR metadata, for frames without their own.
    fn picture(f: VideoFrame, pts: f64, hdr: &sharpsight_media::HdrMetadata) -> Picture {
        let fmt = f.format;
        let code = f.colour.effective_matrix(f.width, f.height);
        let matrix = YuvMatrix::from_h273(code).unwrap_or_else(|| {
            YuvMatrix::guess(f.width, f.height, f.colour.primaries == sharpsight_media::h273::primaries::BT2020)
        });
        let layout = Layout {
            width: f.width,
            height: f.height,
            bytes: fmt.bytes_per_sample as u32,
            bits: fmt.bit_depth as u32,
            msb_aligned: fmt.msb_aligned,
            chroma_shift: (fmt.chroma_shift_x as u32, fmt.chroma_shift_y as u32),
            interleaved: fmt.interleaved_uv,
            matrix,
            full_range: f.colour.is_full_range(),
            chroma_location: chroma(f.colour.chroma_location),
            colours: Colours {
                primaries: Primaries::from_h273(f.colour.primaries)
                    .unwrap_or_else(|| Primaries::guess(f.width, f.height)),
                transfer: Transfer::from_h273(f.colour.transfer),
                peak: hdr_peak(if f.hdr.is_empty() { hdr } else { &f.hdr }),
            },
        };
        let pitches = f.planes.iter().map(|p| p.pitch).collect();
        let planes = match f.memory {
            Memory::Cuda => Planes::Cuda { ptrs: f.planes.iter().map(|p| p.ptr).collect(), pitches },
            Memory::Host => {
                Planes::Host { ptrs: f.planes.iter().map(|p| p.ptr as usize as *const u8).collect(), pitches }
            }
        };
        let (interlaced, tff) = (f.interlaced, f.top_field_first);
        let mut p = Picture::new(pts, layout, planes, Box::new(f));
        p.interlaced = interlaced;
        p.top_field_first = tff;
        p
    }

    /// Single pictures from anywhere in a file, quickly, for the seek bar's thumbnails: its
    /// own reading of the file and its own decoder (on the GPU if there is one), from the
    /// keyframe at or before the time asked for (not decoding on to it exactly).
    pub struct Stills {
        media: Media,
        decoder: VideoDecoder,
        stream: usize,
        start: f64,
        hdr: sharpsight_media::HdrMetadata,
    }

    impl Stills {
        pub fn open(path: &Path) -> Result<Self> {
            let media = Media::open(path)?;
            let Some(stream) = media.best_stream(StreamKind::Video, None) else { bail!("there's no video in it") };
            let si = &media.info().streams[stream];
            let vi = si.video.clone().context("the video stream has no picture size")?;
            let mut opts = VideoDecoderOptions { extra_hw_frames: 0, threads: 2, ..Default::default() };
            if cfg!(target_os = "macos") {
                opts.videotoolbox = !(si.codec == "h264" && vi.field_order.interlaced());
            } else if let Ok(cuda) = sharpsight_cuda::Cuda::get() {
                opts.cuda_context = Some(CudaContext(cuda.context()));
            }
            let decoder = VideoDecoder::new(&media, stream, &opts)?;
            let start = media.info().start_time.unwrap_or(0.0);
            Ok(Self { media, decoder, stream, start, hdr: vi.hdr })
        }

        /// The picture from the keyframe at or before `secs`, or None past the end.
        pub fn at(&mut self, secs: f64) -> Result<Option<Picture>> {
            self.media.seek(secs + self.start)?;
            self.decoder.flush();
            let mut sent_eof = false;
            // However many packets it takes (bounded, for a broken file).
            for _ in 0..5000 {
                if let Some(f) = self.decoder.receive()? {
                    let pts = f.pts.unwrap_or(secs + self.start) - self.start;
                    return Ok(Some(picture(f, pts, &self.hdr)));
                }
                if self.decoder.finished() {
                    return Ok(None);
                }
                if sent_eof {
                    continue;
                }
                match self.media.read_packet()? {
                    Some(p) if p.stream == self.stream => self.decoder.send(&p)?,
                    Some(_) => {}
                    None => {
                        self.decoder.send_eof()?;
                        sent_eof = true;
                    }
                }
            }
            Ok(None)
        }
    }

    /// The furthest back (seconds) a seek that landed after its target tries again from.
    const MAX_BACK: f64 = 8.0;

    impl Source for FfmpegSource {
        fn info(&self) -> VideoInfo {
            self.info.clone()
        }

        fn next(&mut self) -> Result<Next> {
            loop {
                if let Some(f) = self.decoder.receive()? {
                    let frame_time = 1.0 / self.info.fps.max(1.0);
                    if let (Some(t), Some(pts)) = (self.drop_before, f.pts)
                        && pts < t - frame_time * 0.5
                    {
                        self.dropped = Some(f);
                        continue;
                    }
                    self.drop_before = None;
                    self.dropped = None;
                    if let (Some((target, back)), Some(pts)) = (self.overshoot.take(), f.pts)
                        && pts > target + frame_time * 0.5
                        && target > self.start
                        && back <= MAX_BACK
                    {
                        // Started after where we wanted: from further back.
                        let from = (target - back).max(self.start);
                        log::debug!(
                            "video: seeking to {:.3} began at {:.3}; again from {:.3}",
                            target - self.start,
                            pts - self.start,
                            from - self.start
                        );
                        self.serial = self.demuxer.seek_before(from, target);
                        self.decoder.flush();
                        self.dropped = None;
                        self.eof_sent = false;
                        self.drop_before = Some(target);
                        // From the start there's no further back.
                        let next = if from <= self.start { f64::INFINITY } else { back * 2.0 };
                        self.overshoot = Some((target, next));
                        continue;
                    }
                    self.overshoot = None;
                    return Ok(Next::Picture(self.picture(f)?));
                }
                if self.decoder.finished() {
                    if let Some(f) = self.dropped.take() {
                        // Sought past the last frame: that's the one to show.
                        self.drop_before = None;
                        self.overshoot = None;
                        return Ok(Next::Picture(self.picture(f)?));
                    }
                    return Ok(Next::End);
                }
                if self.eof_sent {
                    // Draining; receive says when it's done.
                    continue;
                }
                let Some((serial, item)) = self.reader.next(Duration::from_millis(30)) else {
                    if let Some(e) = self.reader.error() {
                        bail!("{e}");
                    }
                    return Ok(Next::Wait);
                };
                if serial != self.serial {
                    // A seek elsewhere (another stream's).
                    self.decoder.flush();
                    self.dropped = None;
                    self.serial = serial;
                    self.eof_sent = false;
                    self.drop_before = Some(self.reader.serial().1);
                    self.overshoot = None;
                }
                match item {
                    Item::Packet(p) => self.decoder.send(&p)?,
                    Item::End => {
                        self.decoder.send_eof()?;
                        self.eof_sent = true;
                    }
                }
            }
        }

        fn seek(&mut self, secs: f64) -> Result<()> {
            let target = secs + self.start;
            self.serial = self.demuxer.seek(target);
            self.decoder.flush();
            self.dropped = None;
            self.eof_sent = false;
            self.last_pts = None;
            self.drop_before = Some(target);
            self.overshoot = Some((target, 1.0));
            Ok(())
        }

        fn path(&self) -> DecodePath {
            self.decoder.path()
        }
    }
}

/// Clockwise degrees as quarter turns (0 to 3); a stray angle goes to the nearest.
pub fn quarter_turns(degrees: f64) -> u32 {
    if !degrees.is_finite() {
        return 0;
    }
    ((degrees / 90.0).round() as i64).rem_euclid(4) as u32
}

/// An image of `w` x `h` items turned `turns` quarter turns clockwise, and its new size.
pub fn turned<T: Copy>(data: &[T], w: u32, h: u32, turns: u32) -> (Vec<T>, u32, u32) {
    let (w, h) = (w as usize, h as usize);
    let turns = turns % 4;
    if turns == 0 {
        return (data.to_vec(), w as u32, h as u32);
    }
    let (nw, nh) = if turns == 2 { (w, h) } else { (h, w) };
    let mut out = Vec::with_capacity(data.len());
    for y in 0..nh {
        for x in 0..nw {
            // Where the new picture's (x, y) was in the old.
            let (sx, sy) = match turns {
                1 => (y, h - 1 - x),
                2 => (w - 1 - x, h - 1 - y),
                _ => (w - 1 - y, x),
            };
            out.push(data[sy * w + sx]);
        }
    }
    (out, nw as u32, nh as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_as_quarter_turns() {
        assert_eq!(quarter_turns(0.0), 0);
        assert_eq!(quarter_turns(90.0), 1);
        assert_eq!(quarter_turns(-90.0), 3);
        assert_eq!(quarter_turns(180.0), 2);
        assert_eq!(quarter_turns(270.000_001), 3);
        assert_eq!(quarter_turns(360.0), 0);
        assert_eq!(quarter_turns(f64::NAN), 0);
    }

    #[test]
    fn turning() {
        // 1 2 3
        // 4 5 6
        let d = [1, 2, 3, 4, 5, 6];
        assert_eq!(turned(&d, 3, 2, 0), (d.to_vec(), 3, 2));
        // A quarter turn clockwise: the left column becomes the top row.
        assert_eq!(turned(&d, 3, 2, 1), (vec![4, 1, 5, 2, 6, 3], 2, 3));
        assert_eq!(turned(&d, 3, 2, 2), (vec![6, 5, 4, 3, 2, 1], 3, 2));
        assert_eq!(turned(&d, 3, 2, 3), (vec![3, 6, 2, 5, 1, 4], 2, 3));
    }
}
