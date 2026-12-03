//! Where decoded pictures come from, as the engine takes them: on the GPU (NVDEC's CUDA
//! memory) or in host memory (decoded on the CPU), with what's needed to convert them.

use std::any::Any;

use anyhow::Result;
use sharpsight_cuda::kernels::{ChromaLocation, YuvMatrix};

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
    pub fps: f64,
    pub duration: Option<f64>,
    /// "H.264 (High)".
    pub codec: String,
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

/// The ffmpeg-tool decoder carried over from Cameo (8-bit 4:2:0; NVDEC for H.264/HEVC on
/// Windows). Stands in until the in-process FFmpeg source replaces it.
pub mod pipe {
    use std::path::Path;

    use sharpsight_core::{FrameSource, YuvMatrix as M};
    use sharpsight_decode::{DecodeOptions, FfmpegSource, HwDecode};

    use super::*;

    pub struct PipeSource {
        inner: FfmpegSource,
        on_gpu: Option<bool>,
    }

    impl PipeSource {
        pub fn open(path: &Path) -> Result<Self> {
            let opts = DecodeOptions { yuv: true, cuda: true, hwdec: HwDecode::Auto, ..Default::default() };
            Ok(Self { inner: FfmpegSource::open(path, opts)?, on_gpu: None })
        }
    }

    impl Source for PipeSource {
        fn info(&self) -> VideoInfo {
            let i = self.inner.info();
            VideoInfo {
                width: i.width,
                height: i.height,
                aspect: i.width as f64 / i.height.max(1) as f64,
                fps: i.fps,
                duration: i.frames.map(|f| f as f64 / i.fps),
                codec: String::new(),
            }
        }

        fn next(&mut self) -> Result<Next> {
            let Some(frame) = self.inner.next_frame()? else { return Ok(Next::End) };
            let (w, h) = (frame.width, frame.height);
            let pts = frame.pts.as_secs_f64();
            let Some(yuv) = frame.yuv else { anyhow::bail!("the decoder gave RGBA, not YUV") };
            let matrix = match yuv.colour.matrix {
                M::Bt601 => YuvMatrix::Bt601,
                M::Bt709 => YuvMatrix::Bt709,
                M::Bt2020 => YuvMatrix::Bt2020,
            };
            let mut layout = Layout {
                width: w,
                height: h,
                bytes: 1,
                bits: 8,
                msb_aligned: false,
                chroma_shift: (1, 1),
                interleaved: false,
                matrix,
                full_range: yuv.colour.full_range,
                chroma_location: ChromaLocation::Left,
            };
            if let Some(cuda) = &yuv.cuda {
                self.on_gpu = Some(true);
                let (pitch, chroma, _) = sharpsight_core::gpu_share::nv12_layout(w, h);
                layout.interleaved = true;
                let planes =
                    Planes::Cuda { ptrs: vec![cuda.pointer, cuda.pointer + chroma], pitches: vec![pitch as usize; 2] };
                return Ok(Next::Picture(Picture::new(pts, layout, planes, Box::new(yuv))));
            }
            self.on_gpu = Some(false);
            layout.interleaved = yuv.nv12;
            let luma = (w * h) as usize;
            let (cw, ch) = sharpsight_core::Yuv::chroma_size(w, h);
            let base = yuv.planes.as_ptr();
            // SAFETY: offsets within `planes`, which the picture keeps.
            let planes = unsafe {
                if yuv.nv12 {
                    Planes::Host { ptrs: vec![base, base.add(luma)], pitches: vec![w as usize, cw as usize * 2] }
                } else {
                    let c = (cw * ch) as usize;
                    Planes::Host {
                        ptrs: vec![base, base.add(luma), base.add(luma + c)],
                        pitches: vec![w as usize, cw as usize, cw as usize],
                    }
                }
            };
            Ok(Next::Picture(Picture::new(pts, layout, planes, Box::new(yuv))))
        }

        fn seek(&mut self, secs: f64) -> Result<()> {
            let fps = self.inner.info().fps.max(1.0);
            Ok(self.inner.seek((secs * fps).round().max(0.0) as u64)?)
        }

        fn path(&self) -> DecodePath {
            match self.on_gpu {
                Some(false) => DecodePath::Cpu {
                    reason: "this decoder only takes 8-bit H.264 and HEVC to the GPU (the in-process one will \
                             replace it)"
                        .into(),
                },
                _ => DecodePath::Gpu,
            }
        }
    }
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
    use crate::demux::{Demuxer, Item, StreamReader};

    pub struct FfmpegSource {
        demuxer: Arc<Demuxer>,
        reader: StreamReader,
        decoder: VideoDecoder,
        info: VideoInfo,
        /// The file's first timestamp: positions are from it.
        start: f64,
        serial: u64,
        /// After a seek, frames before this (file time) are dropped.
        drop_before: Option<f64>,
        eof_sent: bool,
        /// The last frame's time and duration, for frames without one.
        last_pts: Option<f64>,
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

    impl FfmpegSource {
        /// Opens `path`'s best video stream, decoding on the GPU if there's one to use.
        /// Returns the demuxer too, for the audio and subtitles.
        pub fn open(path: &Path, extra_streams: &[(usize, bool)]) -> Result<(Self, Arc<Demuxer>)> {
            let media = Media::open(path)?;
            let Some(stream) = media.best_stream(StreamKind::Video, None) else { bail!("there's no video in it") };
            let si = media.info().streams[stream].clone();
            let vi = si.video.clone().context("the video stream has no picture size")?;
            let mut opts = VideoDecoderOptions::default();
            match sharpsight_cuda::Cuda::get() {
                Ok(cuda) => opts.cuda_context = Some(CudaContext(cuda.context())),
                Err(e) => opts.no_gpu_reason = Some(format!("{e:#}")),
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
            let duration = media.info().duration.or(si.duration);
            let info = VideoInfo {
                width: vi.width,
                height: vi.height,
                aspect: vi.width as f64 * sar / vi.height.max(1) as f64,
                fps,
                duration,
                codec,
            };
            let mut streams = vec![(stream, false)];
            streams.extend_from_slice(extra_streams);
            let demuxer = Arc::new(Demuxer::start(media, &streams));
            let reader = demuxer.reader(stream);
            let s = Self {
                demuxer: demuxer.clone(),
                reader,
                decoder,
                info,
                start,
                serial: 0,
                drop_before: None,
                eof_sent: false,
                last_pts: None,
            };
            Ok((s, demuxer))
        }

        fn picture(&mut self, f: VideoFrame) -> Result<Picture> {
            let frame_time = 1.0 / self.info.fps.max(1.0);
            let pts = f.pts.or(self.last_pts.map(|p| p + f.duration.unwrap_or(frame_time))).unwrap_or(self.start);
            self.last_pts = Some(pts);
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
            };
            let pitches = f.planes.iter().map(|p| p.pitch).collect();
            let planes = match f.memory {
                Memory::Cuda => Planes::Cuda { ptrs: f.planes.iter().map(|p| p.ptr).collect(), pitches },
                Memory::Host => {
                    Planes::Host { ptrs: f.planes.iter().map(|p| p.ptr as usize as *const u8).collect(), pitches }
                }
            };
            let (interlaced, tff) = (f.interlaced, f.top_field_first);
            let mut p = Picture::new(pts - self.start, layout, planes, Box::new(f));
            p.interlaced = interlaced;
            p.top_field_first = tff;
            Ok(p)
        }
    }

    impl Source for FfmpegSource {
        fn info(&self) -> VideoInfo {
            self.info.clone()
        }

        fn next(&mut self) -> Result<Next> {
            loop {
                if let Some(f) = self.decoder.receive()? {
                    let frame_time = 1.0 / self.info.fps.max(1.0);
                    if let (Some(t), Some(pts)) = (self.drop_before, f.pts) {
                        if pts < t - frame_time * 0.5 {
                            continue;
                        }
                    }
                    self.drop_before = None;
                    return Ok(Next::Picture(self.picture(f)?));
                }
                if self.decoder.finished() {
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
                    self.serial = serial;
                    self.eof_sent = false;
                    self.drop_before = Some(self.reader.serial().1);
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
            self.eof_sent = false;
            self.last_pts = None;
            self.drop_before = Some(target);
            Ok(())
        }

        fn path(&self) -> DecodePath {
            self.decoder.path()
        }
    }
}
