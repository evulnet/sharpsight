//! Video decoding: on the GPU's decoder through FFmpeg's CUDA hwaccel, into CUDA memory,
//! where it can; on the CPU where it can't, saying why.

use std::ffi::{CString, c_int, c_void};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};

use crate::format::{HostLayout, Memory, PixDesc, Plane, PlaneFormat, host_layout};
use crate::info::{Colour, HdrMetadata, Rational};
use crate::reason::Facts;
use crate::{ErrBuf, Media, Packet, check, cstr, ffi, seconds};

/// A `CUcontext`. Pass the device's primary context (the one NVIDIA's Video Effects SDK
/// uses too), so decoded frames are in memory the rest of the pipeline reads directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaContext(pub *mut c_void);

// SAFETY: a CUDA context can be used from any thread; this is only its handle.
unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

#[derive(Debug, Clone)]
pub struct VideoDecoderOptions {
    /// Decode on the GPU, in this context. None decodes on the CPU.
    pub cuda_context: Option<CudaContext>,
    /// Without a CUDA context, decode with VideoToolbox (Macs), copying frames out to
    /// host memory.
    pub videotoolbox: bool,
    /// Surfaces beyond what the codec needs, for frames the player holds queued.
    pub extra_hw_frames: u32,
    /// Decoding threads; 0 lets FFmpeg choose (one a core), except with the GPU, where a
    /// few do (NVDEC has 32 surfaces, and each frame thread takes one). If the GPU then
    /// turns out unable to, the decoder starts again on the CPU with them all.
    pub threads: u32,
    /// The reason [`VideoDecoder::path`] gives without a CUDA context; "no NVIDIA GPU"
    /// unless set (say, "GPU decoding is turned off").
    pub no_gpu_reason: Option<String>,
}

impl Default for VideoDecoderOptions {
    fn default() -> Self {
        Self { cuda_context: None, videotoolbox: false, extra_hw_frames: 8, threads: 0, no_gpu_reason: None }
    }
}

/// Where video is being decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodePath {
    /// On the GPU's video decoder (NVDEC, into CUDA memory; or VideoToolbox, copied out).
    Gpu,
    /// On the CPU, and why, in words for the GUI ("this GPU's video decoder can't do H.264
    /// High 4:4:4 Predictive").
    Cpu { reason: String },
}

impl DecodePath {
    pub fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu)
    }
}

impl std::fmt::Display for DecodePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gpu if cfg!(target_os = "macos") => f.write_str("GPU (VideoToolbox)"),
            Self::Gpu => f.write_str("GPU (NVDEC)"),
            Self::Cpu { reason } => write!(f, "CPU: {reason}"),
        }
    }
}

/// A decoder's [`DecodePath`], readable from any thread while the decoder works.
#[derive(Debug, Clone)]
pub struct PathWatch(Arc<Mutex<DecodePath>>);

impl PathWatch {
    pub fn get(&self) -> DecodePath {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

pub struct VideoDecoder {
    raw: *mut ffi::ssm_vdec,
    stream: usize,
    no_gpu_reason: String,
    serial: c_int,
    /// Where the last frame came out, if one has.
    last_memory: Option<Memory>,
    path: Arc<Mutex<DecodePath>>,
    /// It has given its last frame after an end of stream.
    finished: bool,
}

// SAFETY: the codec context belongs to this value alone; FFmpeg's decoders may be driven
// from any thread, one at a time (which &mut guarantees). Its own threads are FFmpeg's.
unsafe impl Send for VideoDecoder {}

impl VideoDecoder {
    pub fn new(media: &Media, stream: usize, opts: &VideoDecoderOptions) -> Result<Self> {
        let info = media.info().streams.get(stream).with_context(|| format!("there's no stream {stream}"))?;
        if info.kind != crate::StreamKind::Video {
            bail!("stream {stream} isn't video");
        }
        let raw_opts = ffi::ssm_vdec_opts {
            cuda_ctx: opts.cuda_context.map_or(std::ptr::null_mut(), |c| c.0),
            videotoolbox: c_int::from(opts.videotoolbox),
            extra_hw_frames: opts.extra_hw_frames.min(64) as c_int,
            threads: opts.threads.min(64) as c_int,
        };
        let mut raw = std::ptr::null_mut();
        let mut err = ErrBuf::new();
        // SAFETY: an open context, a stream index in range, and out-parameters.
        let code = unsafe { ffi::ssm_vdec_open(media.raw, stream as c_int, &raw_opts, &mut raw, err.ptr(), err.len()) };
        if code < 0 {
            bail!("opening the {} decoder: {}", crate::reason::codec_name(&info.codec), err.message(code));
        }
        let mut decoder = Self {
            raw,
            stream,
            no_gpu_reason: opts.no_gpu_reason.clone().unwrap_or_else(|| "no NVIDIA GPU".into()),
            serial: -1,
            last_memory: None,
            path: Arc::new(Mutex::new(DecodePath::Gpu)),
            finished: false,
        };
        decoder.update_path(true);
        Ok(decoder)
    }

    /// Where it's decoding. Until the first frame this is where it means to (the GPU,
    /// given a context, unless it already knows it can't), so poll it again after: setting
    /// up the GPU decoder only happens with the first packets, and can fail then.
    pub fn path(&self) -> DecodePath {
        self.watch().get()
    }

    /// A handle for reading [`VideoDecoder::path`] from other threads.
    pub fn watch(&self) -> PathWatch {
        PathWatch(self.path.clone())
    }

    pub fn stream(&self) -> usize {
        self.stream
    }

    /// Hands it a packet. Frames that come of it are taken with [`VideoDecoder::receive`].
    pub fn send(&mut self, packet: &Packet) -> Result<()> {
        if packet.stream != self.stream {
            bail!("a packet of stream {} was sent to the decoder of stream {}", packet.stream, self.stream);
        }
        // SAFETY: our decoder and a live packet (the decoder takes its own reference).
        let code = unsafe { ffi::ssm_vdec_send(self.raw, packet.raw) };
        self.update_path(false);
        check(code, "decoding video")?;
        Ok(())
    }

    /// Tells it there are no more packets, so the frames it holds come out.
    pub fn send_eof(&mut self) -> Result<()> {
        // SAFETY: our decoder; null means the end.
        let code = unsafe { ffi::ssm_vdec_send(self.raw, std::ptr::null()) };
        self.update_path(false);
        check(code, "finishing decoding video")?;
        Ok(())
    }

    /// The next decoded frame, or None if it needs more packets (or, after
    /// [`VideoDecoder::send_eof`], has no more: see [`VideoDecoder::finished`]).
    pub fn receive(&mut self) -> Result<Option<VideoFrame>> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: our decoder and an out-parameter.
        let code = unsafe { ffi::ssm_vdec_receive(self.raw, &mut raw) };
        match check(code, "decoding video") {
            Ok(ffi::OK) => {}
            Ok(c) => {
                self.finished = c == ffi::EOF;
                self.update_path(false);
                return Ok(None);
            }
            Err(e) => {
                self.update_path(false);
                return Err(e);
            }
        }
        let frame = VideoFrame::wrap(raw, self.raw);
        if let Ok(f) = &frame
            && self.last_memory != Some(f.memory)
        {
            self.last_memory = Some(f.memory);
            self.update_path(true);
        }
        self.update_path(false);
        frame.map(Some)
    }

    /// True once all frames are out after [`VideoDecoder::send_eof`].
    pub fn finished(&self) -> bool {
        self.finished
    }

    /// Drops what it holds, after a seek.
    pub fn flush(&mut self) {
        // SAFETY: our decoder.
        unsafe { ffi::ssm_vdec_flush(self.raw) };
        self.finished = false;
    }

    fn update_path(&mut self, force: bool) {
        // SAFETY: our decoder.
        let serial = unsafe { ffi::ssm_vdec_serial(self.raw) };
        if serial == self.serial && !force {
            return;
        }
        let mut s: ffi::ssm_vdec_status = ffi::zeroed();
        // SAFETY: our decoder and an out-parameter.
        unsafe { ffi::ssm_vdec_get_status(self.raw, &mut s) };
        self.serial = s.serial;
        let facts = facts(&s);
        let path = match (facts.cpu_reason(&self.no_gpu_reason), self.last_memory) {
            // Frames in CUDA memory settle it, whatever came before.
            (_, Some(Memory::Cuda)) => DecodePath::Gpu,
            // As do VideoToolbox's, copied out (the CPU took over only if FFmpeg fell back).
            (_, Some(Memory::Host)) if s.hw_frames != 0 && facts.cpu_reason(&self.no_gpu_reason).is_none() => {
                DecodePath::Gpu
            }
            (Some(reason), _) => DecodePath::Cpu { reason },
            (None, Some(Memory::Host)) if s.hw_state == ffi::HW_TRYING || s.hw_state == ffi::HW_PENDING => {
                DecodePath::Cpu { reason: "the GPU decoder wasn't used (FFmpeg didn't say why)".into() }
            }
            (None, _) => DecodePath::Gpu,
        };
        let mut current = self.path.lock().unwrap_or_else(|e| e.into_inner());
        if *current != path {
            match &path {
                DecodePath::Gpu => log::info!("decoding {} on the GPU", facts.describe()),
                DecodePath::Cpu { reason } => log::info!("decoding {} on the CPU: {reason}", facts.describe()),
            }
            if log::log_enabled!(log::Level::Debug) && !facts.messages.is_empty() {
                log::debug!("FFmpeg said: {}", facts.messages.join(" | "));
            }
            *current = path;
        }
    }
}

fn facts(s: &ffi::ssm_vdec_status) -> Facts {
    let desc = PixDesc::get(s.sw_pix_fmt);
    let messages = s.messages[..(s.nb_messages.clamp(0, ffi::MAX_MESSAGES as c_int) as usize)]
        .iter()
        // SAFETY: NUL-terminated by the shim.
        .filter_map(|m| unsafe { cstr(m.as_ptr()) })
        .collect();
    let device_error = (s.device_error < 0).then(|| crate::error_string(s.device_error));
    Facts {
        state: s.hw_state,
        device_error,
        // SAFETY: FFmpeg's static strings.
        codec: unsafe { cstr(ffi::ssm_codec_name(s.codec_id)) }.unwrap_or_default(),
        profile: unsafe { cstr(ffi::ssm_profile_name(s.codec_id, s.profile)) },
        chroma: desc.as_ref().map(|d| d.chroma()),
        depth: desc.as_ref().map(|d| d.depth()),
        width: s.width.max(0) as u32,
        height: s.height.max(0) as u32,
        messages,
    }
}

impl Drop for VideoDecoder {
    fn drop(&mut self) {
        // SAFETY: ours, closed once. Frames still held keep what they need alive.
        unsafe { ffi::ssm_vdec_close(self.raw) };
    }
}

/// A decoded picture. It owns FFmpeg's frame (and so, for CUDA frames, its surface in the
/// decoder's pool) until dropped.
pub struct VideoFrame {
    raw: *mut ffi::ssm_frame,
    /// After cropping.
    pub width: u32,
    pub height: u32,
    /// Seconds (FFmpeg's best-effort timestamp), on the file's timeline.
    pub pts: Option<f64>,
    pub duration: Option<f64>,
    pub interlaced: bool,
    pub top_field_first: bool,
    /// Extra fields to show it for (telecine): it lasts (2 + repeat_pict) fields.
    pub repeat_pict: i32,
    pub keyframe: bool,
    /// 0:1 when the frame doesn't say (VP9, ProRes): use the stream's then.
    pub sample_aspect_ratio: Rational,
    pub colour: Colour,
    pub hdr: HdrMetadata,
    /// The frame carries HDR10+ dynamic metadata.
    pub hdr10plus: bool,
    /// The frame carries Dolby Vision metadata (an RPU).
    pub dolby_vision: bool,
    pub memory: Memory,
    pub planes: Vec<Plane>,
    pub format: PlaneFormat,
}

// SAFETY: the frame's buffers are reference-counted with atomics, and only this value uses it.
unsafe impl Send for VideoFrame {}

impl VideoFrame {
    fn wrap(raw: *mut ffi::ssm_frame, decoder: *mut ffi::ssm_vdec) -> Result<Self> {
        let mut frame = Self {
            raw,
            width: 0,
            height: 0,
            pts: None,
            duration: None,
            interlaced: false,
            top_field_first: false,
            repeat_pict: 0,
            keyframe: false,
            sample_aspect_ratio: Rational::default(),
            colour: Colour::default(),
            hdr: HdrMetadata::default(),
            hdr10plus: false,
            dolby_vision: false,
            memory: Memory::Host,
            planes: Vec::new(),
            format: PlaneFormat {
                name: "",
                bit_depth: 8,
                bytes_per_sample: 1,
                chroma_shift_x: 1,
                chroma_shift_y: 1,
                interleaved_uv: false,
                msb_aligned: true,
            },
        };
        let mut f = frame.info();
        let colour = Colour::from_ffmpeg(&f.colour);
        let (format, colour) = if f.cuda != 0 {
            let desc = PixDesc::get(f.sw_format).context("a GPU frame in an unknown format")?;
            let format = PlaneFormat::from_desc(&desc)
                .with_context(|| format!("the GPU decoder gave frames in {}, which isn't a YUV layout", desc.name))?;
            (format, colour)
        } else {
            let desc = PixDesc::get(f.format).context("a frame in an unknown format")?;
            match host_layout(&desc, colour) {
                HostLayout::Pass { format, colour } => (format, colour),
                HostLayout::Convert(c) => {
                    let to = CString::new(c.to).expect("no NUL");
                    // SAFETY: our decoder and frame; the shim swaps the frame's picture.
                    let code = unsafe {
                        ffi::ssm_vdec_convert(
                            decoder,
                            frame.raw,
                            to.as_ptr(),
                            c.src_full as c_int,
                            c.dst_full as c_int,
                            c.matrix,
                        )
                    };
                    check(code, &format!("converting {} to {}", desc.name, c.to))?;
                    f = frame.info();
                    let desc = PixDesc::get(f.format).context("a converted frame in an unknown format")?;
                    (PlaneFormat::from_desc(&desc).context("swscale's output isn't planar YUV")?, c.colour)
                }
            }
        };
        let (left, top) = if f.cuda != 0 { (f.crop_left.max(0) as u32, f.crop_top.max(0) as u32) } else { (0, 0) };
        frame.width = (f.width.max(0) as u32).saturating_sub(left);
        frame.height = (f.height.max(0) as u32).saturating_sub(top);
        frame.pts = seconds(f.pts, f.tb_num, f.tb_den);
        frame.duration = seconds(f.duration, f.tb_num, f.tb_den).filter(|&d| d > 0.0);
        frame.interlaced = f.interlaced != 0;
        frame.top_field_first = f.top_field_first != 0;
        frame.repeat_pict = f.repeat_pict;
        frame.keyframe = f.key != 0;
        frame.sample_aspect_ratio = Rational::new(f.sar_num, f.sar_den);
        frame.colour = colour;
        frame.hdr = HdrMetadata::from_ffmpeg(&f.hdr);
        frame.hdr10plus = f.hdr10plus != 0;
        frame.dolby_vision = f.dovi != 0;
        frame.memory = if f.cuda != 0 { Memory::Cuda } else { Memory::Host };
        frame.planes = format.planes(&f.data, &f.linesize, frame.width, frame.height, left, top);
        frame.format = format;
        Ok(frame)
    }

    fn info(&self) -> ffi::ssm_frame_info {
        let mut f: ffi::ssm_frame_info = ffi::zeroed();
        // SAFETY: our frame and an out-parameter.
        unsafe { ffi::ssm_frame_get_info(self.raw, &mut f) };
        f
    }

    /// The picture's bytes, copied out of host memory into one buffer, planes one after
    /// another with rows tightly packed (for tests and tools; None for CUDA frames).
    pub fn to_packed(&self) -> Option<Vec<u8>> {
        if self.memory != Memory::Host {
            return None;
        }
        let per = self.format.bytes_per_sample as usize * if self.format.interleaved_uv { 2 } else { 1 };
        let mut out = Vec::new();
        for (i, p) in self.planes.iter().enumerate() {
            let row = p.width as usize * if i == 0 { self.format.bytes_per_sample as usize } else { per };
            for y in 0..p.height as usize {
                // SAFETY: the plane holds `height` rows of at least `row` bytes, `pitch` apart,
                // alive as long as the frame.
                let line = unsafe { std::slice::from_raw_parts((p.ptr as usize + y * p.pitch) as *const u8, row) };
                out.extend_from_slice(line);
            }
        }
        Some(out)
    }
}

impl Drop for VideoFrame {
    fn drop(&mut self) {
        // SAFETY: ours, freed once.
        unsafe { ffi::ssm_frame_free(self.raw) };
    }
}

impl std::fmt::Debug for VideoFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VideoFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pts", &self.pts)
            .field("memory", &self.memory)
            .field("format", &self.format.name)
            .field("colour", &self.colour)
            .finish_non_exhaustive()
    }
}
