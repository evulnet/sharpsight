//! Prints what a file holds (streams, chapters, attachments), then decodes some of it:
//! N frames of the best video stream on the CPU and, if there's an NVIDIA GPU (or on a Mac,
//! with VideoToolbox), on it; the best audio stream; and every subtitle stream.
//!
//!   cargo run -p sharpsight-media --example probe -- FILE [--frames N] [--seek SECONDS] [--no-gpu]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use sharpsight_media::{
    AudioDecoder, AudioOutput, CudaContext, Media, Memory, StreamKind, SubEvent, SubtitleDecoder, VideoDecoder,
    VideoDecoderOptions, VideoFrame,
};

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let mut args = std::env::args().skip(1);
    let mut path = None;
    let mut frames = 120;
    let mut seek = None;
    let mut gpu = true;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--frames" => frames = args.next().context("--frames N")?.parse()?,
            "--seek" => seek = Some(args.next().context("--seek SECONDS")?.parse::<f64>()?),
            "--no-gpu" => gpu = false,
            _ if path.is_none() => path = Some(a),
            _ => bail!("unexpected argument {a}"),
        }
    }
    let path = path.context("usage: probe FILE [--frames N] [--seek SECONDS] [--no-gpu]")?;
    println!("FFmpeg {}", sharpsight_media::ffmpeg_version());

    let media = open(&path)?;
    describe(&media);

    let Some(video) = media.best_stream(StreamKind::Video, None) else {
        println!("no video");
        return decode_others(&path);
    };
    decode_video(&path, video, frames, None, false, seek)?;
    if gpu && cfg!(target_os = "macos") {
        decode_video(&path, video, frames, None, true, None)?;
    } else if gpu {
        match Cuda::load() {
            Ok(cuda) => decode_video(&path, video, frames, Some(&cuda), false, None)?,
            Err(e) => println!("\nGPU: skipped ({e:#})"),
        }
    }
    decode_others(&path)
}

fn open(path: &str) -> Result<Media> {
    let lower = path.to_ascii_lowercase();
    if [".srt", ".ass", ".ssa", ".vtt", ".sup", ".idx", ".sub"].iter().any(|e| lower.ends_with(e)) {
        Media::open_subtitle_file(path)
    } else {
        Media::open(path)
    }
}

fn describe(media: &Media) {
    let info = media.info();
    println!(
        "format {} ({}), duration {}, bit rate {}, title {:?}",
        info.format_name,
        info.format_long_name,
        info.duration.map_or("?".into(), |d| format!("{d:.3} s")),
        info.bit_rate.map_or("?".into(), |b| format!("{} kb/s", b / 1000)),
        info.title,
    );
    for s in &info.streams {
        let mut line = format!("  #{} {:?} {}", s.index, s.kind, s.codec);
        if let Some(p) = &s.profile {
            line += &format!(" ({p})");
        }
        if let Some(l) = &s.language {
            line += &format!(" [{l}]");
        }
        if let Some(t) = &s.title {
            line += &format!(" \"{t}\"");
        }
        let d = &s.disposition;
        for (on, name) in [
            (d.default, "default"),
            (d.forced, "forced"),
            (d.hearing_impaired, "SDH"),
            (d.visual_impaired, "AD"),
            (d.commentary, "commentary"),
            (d.attached_pic, "cover"),
        ] {
            if on {
                line += &format!(" {name}");
            }
        }
        if let Some(v) = &s.video {
            line += &format!(
                ": {}x{} SAR {}:{} {:.3} fps, {} {}-bit {}, matrix {} prim {} trc {} range {:?} chroma {:?}, {:?}",
                v.width,
                v.height,
                v.sample_aspect_ratio.num,
                v.sample_aspect_ratio.den,
                v.avg_frame_rate.to_f64().unwrap_or(0.0),
                v.pixel_format.as_deref().unwrap_or("?"),
                v.bit_depth.unwrap_or(0),
                v.chroma_subsampling.as_deref().unwrap_or("?"),
                v.colour.matrix,
                v.colour.primaries,
                v.colour.transfer,
                v.colour.range,
                v.colour.chroma_location,
                v.field_order,
            );
            if let Some(r) = v.rotation {
                line += &format!(", rotate {r}");
            }
            if !v.hdr.is_empty() {
                line += &format!(", HDR {:?}", v.hdr);
            }
            if let Some(dv) = v.dolby_vision {
                line += &format!(", Dolby Vision {dv:?}");
            }
        }
        if let Some(a) = &s.audio {
            line += &format!(": {} Hz, {} channels ({})", a.sample_rate, a.channels, a.channel_layout);
        }
        if let Some(t) = &s.subtitle {
            line += if t.bitmap { ": bitmap" } else { ": text" };
            if t.width > 0 {
                line += &format!(" {}x{}", t.width, t.height);
            }
        }
        println!("{line}");
    }
    for c in &info.chapters {
        println!("  chapter {:.3}-{:.3} {:?}", c.start, c.end, c.title);
    }
    for a in &info.attachments {
        println!("  attachment #{} {:?} {:?}, {} bytes", a.stream, a.filename, a.mime, a.data.len());
    }
}

fn decode_video(
    path: &str,
    stream: usize,
    frames: usize,
    cuda: Option<&Cuda>,
    videotoolbox: bool,
    seek: Option<f64>,
) -> Result<()> {
    let mut media = open(path)?;
    let opts =
        VideoDecoderOptions { cuda_context: cuda.map(|c| CudaContext(c.ctx)), videotoolbox, ..Default::default() };
    let mut dec = VideoDecoder::new(&media, stream, &opts)?;
    let gpu = cuda.is_some() || videotoolbox;
    println!("\n{} decoding, path before the first frame: {}", if gpu { "GPU" } else { "CPU" }, dec.path());
    let start = Instant::now();
    let mut n = 0;
    let mut first: Option<VideoFrame> = None;
    let mut interlaced = 0;
    let mut tff = 0;
    let mut last_pts = None;
    let mut eof = false;
    while n < frames {
        match dec.receive()? {
            Some(f) => {
                n += 1;
                interlaced += f.interlaced as usize;
                tff += f.top_field_first as usize;
                last_pts = f.pts;
                if first.is_none() {
                    first = Some(f);
                }
                continue;
            }
            None if dec.finished() => break,
            None => {}
        }
        match media.read_packet()? {
            Some(p) if p.stream == stream => dec.send(&p)?,
            Some(_) => {}
            None if !eof => {
                dec.send_eof()?;
                eof = true;
            }
            None => break,
        }
    }
    let secs = start.elapsed().as_secs_f64();
    println!("  path: {}", dec.path());
    println!(
        "  {n} frames in {secs:.3} s: {:.1} fps (first pts {:?}, last {:?})",
        n as f64 / secs,
        first.as_ref().and_then(|f| f.pts),
        last_pts
    );
    println!("  interlaced {interlaced}/{n}, top field first {tff}/{n}");
    if let Some(f) = &first {
        println!(
            "  frame: {}x{} {:?} {} (depth {}, {} B/sample, chroma shift {},{}, {}, {}), SAR {}:{}, key {}, repeat {}",
            f.width,
            f.height,
            f.memory,
            f.format.name,
            f.format.bit_depth,
            f.format.bytes_per_sample,
            f.format.chroma_shift_x,
            f.format.chroma_shift_y,
            if f.format.interleaved_uv { "interleaved UV" } else { "planar" },
            if f.format.msb_aligned { "MSB-aligned" } else { "LSB-aligned" },
            f.sample_aspect_ratio.num,
            f.sample_aspect_ratio.den,
            f.keyframe,
            f.repeat_pict,
        );
        println!("  colour {:?}, HDR {:?}, HDR10+ {}, DV {}", f.colour, f.hdr, f.hdr10plus, f.dolby_vision);
        for (i, p) in f.planes.iter().enumerate() {
            println!("  plane {i}: {}x{} pitch {}", p.width, p.height, p.pitch);
        }
        println!("  first luma samples: {:?}", first_luma(f, cuda)?);
    }
    drop(first);

    if let Some(t) = seek {
        media.seek(t)?;
        dec.flush();
        let mut dropped = 0;
        let mut landed = None;
        'seek: while let Some(p) = media.read_packet()? {
            if p.stream != stream {
                continue;
            }
            dec.send(&p)?;
            while let Some(f) = dec.receive()? {
                if f.pts.is_some_and(|pts| pts + 1e-3 >= t) {
                    landed = f.pts;
                    break 'seek;
                }
                dropped += 1;
            }
        }
        println!("  seek to {t}: first frame at {landed:?} after dropping {dropped}");
    }
    Ok(())
}

/// The first few luma samples, as numbers of `bit_depth` bits, to compare CPU and GPU.
fn first_luma(f: &VideoFrame, cuda: Option<&Cuda>) -> Result<Vec<u32>> {
    let p = f.planes[0];
    let bytes = 8 * f.format.bytes_per_sample as usize;
    let mut row = vec![0u8; bytes];
    match (f.memory, cuda) {
        (Memory::Cuda, Some(c)) => c.copy(p.ptr, &mut row)?,
        (Memory::Host, _) => {
            // SAFETY: the plane's first row has at least 8 samples (videos here are wider).
            row.copy_from_slice(unsafe { std::slice::from_raw_parts(p.ptr as *const u8, bytes) })
        }
        _ => bail!("a CUDA frame without CUDA"),
    }
    Ok(if f.format.bytes_per_sample == 1 {
        row.iter().map(|&b| b as u32).collect()
    } else {
        let shift = if f.format.msb_aligned { 16 - f.format.bit_depth as u32 } else { 0 };
        row.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32 >> shift).collect()
    })
}

fn decode_others(path: &str) -> Result<()> {
    let mut media = open(path)?;
    let audio = media.best_stream(StreamKind::Audio, None);
    let mut adec = match audio {
        Some(a) => Some(AudioDecoder::new(&media, a, AudioOutput { rate: 48_000, channels: 2 })?),
        None => None,
    };
    let subs: Vec<usize> =
        media.info().streams.iter().filter(|s| s.kind == StreamKind::Subtitle).map(|s| s.index).collect();
    let mut sdecs = Vec::new();
    for &s in &subs {
        let d = SubtitleDecoder::new(&media, s)?;
        if let Some(h) = d.header() {
            println!("\nsubtitles #{s}: ASS header, {} lines", h.lines().count());
        }
        sdecs.push((s, d, 0usize, None::<SubEvent>, 0usize));
    }
    let mut chunks = 0;
    let mut samples = 0;
    let mut first_pts = None;
    let mut last_end = 0.0;
    let mut peak = 0.0f32;
    let start = Instant::now();
    while let Some(p) = media.read_packet()? {
        if Some(p.stream) == audio {
            let a = adec.as_mut().expect("opened");
            a.send(&p)?;
            while let Some(c) = a.receive()? {
                chunks += 1;
                samples += c.samples.len() / 2;
                first_pts.get_or_insert(c.pts);
                last_end = c.pts + (c.samples.len() / 2) as f64 / 48_000.0;
                peak = c.samples.iter().fold(peak, |m, s| m.max(s.abs()));
            }
        } else if let Some((_, d, count, sample, clears)) = sdecs.iter_mut().find(|(s, ..)| *s == p.stream) {
            for e in d.decode(&p)? {
                if matches!(e, SubEvent::Clear { .. }) {
                    *clears += 1;
                    continue;
                }
                *count += 1;
                if sample.is_none() {
                    *sample = Some(e);
                }
            }
        }
    }
    if let Some(a) = adec.as_mut() {
        a.send_eof()?;
        while let Some(c) = a.receive()? {
            chunks += 1;
            samples += c.samples.len() / 2;
            last_end = c.pts + (c.samples.len() / 2) as f64 / 48_000.0;
        }
        println!(
            "\naudio #{}: {chunks} chunks, {samples} samples at 48 kHz stereo ({:.3} s), pts {:?} to {last_end:.3}, peak {peak:.3}, in {:.3} s",
            audio.unwrap(),
            samples as f64 / 48_000.0,
            first_pts,
            start.elapsed().as_secs_f64()
        );
    }
    for (s, _, count, sample, clears) in &sdecs {
        let sample = match sample {
            Some(SubEvent::Ass { start, duration, line }) => format!("ASS at {start:.3} for {duration:?}: {line}"),
            Some(SubEvent::Bitmap { start, end, rects, canvas }) => format!(
                "bitmap at {start:.3} to {end:?}, canvas {canvas:?}, rects {:?}, opaque pixels {}",
                rects.iter().map(|r| (r.x, r.y, r.w, r.h)).collect::<Vec<_>>(),
                rects.iter().map(|r| r.rgba.chunks(4).filter(|p| p[3] > 0).count()).sum::<usize>()
            ),
            _ => "none".into(),
        };
        println!("subtitles #{s}: {count} events, {clears} clears; first: {sample}");
    }
    Ok(())
}

/// The CUDA driver API, loaded at run time, for a primary context to decode into.
struct Cuda {
    ctx: *mut c_void,
    set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
    _lib: libloading::Library,
}

impl Cuda {
    fn load() -> Result<Self> {
        let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        // SAFETY: the NVIDIA driver's library; the types are those of cuda.h.
        unsafe {
            let lib = libloading::Library::new(name).with_context(|| format!("no NVIDIA driver ({name})"))?;
            let init: libloading::Symbol<unsafe extern "C" fn(c_uint) -> c_int> = lib.get(b"cuInit\0")?;
            let device_get: libloading::Symbol<unsafe extern "C" fn(*mut c_int, c_int) -> c_int> =
                lib.get(b"cuDeviceGet\0")?;
            let device_name: libloading::Symbol<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int> =
                lib.get(b"cuDeviceGetName\0")?;
            let retain: libloading::Symbol<unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int> =
                lib.get(b"cuDevicePrimaryCtxRetain\0")?;
            let set_current = *lib.get(b"cuCtxSetCurrent\0")?;
            let memcpy_dtoh = *lib.get(b"cuMemcpyDtoH_v2\0")?;
            let r = init(0);
            if r != 0 {
                bail!("cuInit failed ({r})");
            }
            let mut dev = 0;
            let r = device_get(&mut dev, 0);
            if r != 0 {
                bail!("cuDeviceGet failed ({r})");
            }
            let mut buf = [0 as c_char; 256];
            device_name(buf.as_mut_ptr(), 256, dev);
            println!("\nGPU: {}", std::ffi::CStr::from_ptr(buf.as_ptr()).to_string_lossy());
            let mut ctx = std::ptr::null_mut();
            let r = retain(&mut ctx, dev);
            if r != 0 {
                bail!("cuDevicePrimaryCtxRetain failed ({r})");
            }
            Ok(Self { ctx, set_current, memcpy_dtoh, _lib: lib })
        }
    }

    fn copy(&self, src: u64, dst: &mut [u8]) -> Result<()> {
        // SAFETY: our retained context, and a device pointer to at least dst.len() bytes.
        let r = unsafe {
            (self.set_current)(self.ctx);
            (self.memcpy_dtoh)(dst.as_mut_ptr().cast(), src, dst.len())
        };
        if r != 0 {
            bail!("cuMemcpyDtoH failed ({r})");
        }
        Ok(())
    }
}
