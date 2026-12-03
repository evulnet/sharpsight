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

/// How the picture was decoded, for the panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodePath {
    Gpu,
    Cpu { reason: String },
}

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
    pub fps: f64,
    pub duration: Option<f64>,
    pub codec: String,
}

pub trait Source: Send {
    fn info(&self) -> VideoInfo;
    /// The next picture, or None at the end.
    fn next(&mut self) -> Result<Option<Picture>>;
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
                fps: i.fps,
                duration: i.frames.map(|f| f as f64 / i.fps),
                codec: String::new(),
            }
        }

        fn next(&mut self) -> Result<Option<Picture>> {
            let Some(frame) = self.inner.next_frame()? else { return Ok(None) };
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
                return Ok(Some(Picture::new(pts, layout, planes, Box::new(yuv))));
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
            Ok(Some(Picture::new(pts, layout, planes, Box::new(yuv))))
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
