//! `sharpsight bench`: runs Video Super Resolution over a video's frames and reports how
//! long each mode takes, optionally saving a frame before and after.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sharpsight_core::{Frame, FrameSource, YuvColour, YuvMatrix};
use sharpsight_decode::{DecodeOptions, FfmpegSource, HwDecode};
use sharpsight_vfx::{Colour, Image, Level, Matrix, Mode, Sdk, Stream, SuperRes};

#[derive(clap::Args)]
pub struct Bench {
    pub video: PathBuf,
    /// Modes to time, such as `standard-high`, `highbitrate-ultra`, `denoise-low`,
    /// `bicubic`, or `all`.
    #[arg(long, default_value = "standard-high", value_delimiter = ',')]
    pub mode: Vec<String>,
    /// How many times bigger the output is (scaling modes).
    #[arg(long, default_value_t = 2.0)]
    pub scale: f32,
    /// The output's exact size, WIDTHxHEIGHT, instead of a scale.
    #[arg(long, value_parser = parse_size)]
    pub size: Option<(u32, u32)>,
    /// 0 to 1.
    #[arg(long, default_value_t = 1.0)]
    pub strength: f32,
    /// Frames to time each mode on.
    #[arg(long, default_value_t = 120)]
    pub frames: usize,
    /// Save the first frame, and each mode's result, as PNGs in this folder.
    #[arg(long)]
    pub png: Option<PathBuf>,
}

fn parse_size(s: &str) -> Result<(u32, u32), String> {
    let (w, h) = s.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
    Ok((w.parse().map_err(|_| "bad width")?, h.parse().map_err(|_| "bad height")?))
}

pub fn parse_mode(s: &str) -> Result<Mode> {
    let s = s.trim().to_ascii_lowercase();
    if s == "bicubic" {
        return Ok(Mode::Bicubic);
    }
    let (family, level) =
        s.rsplit_once('-').with_context(|| format!("{s}: expected FAMILY-LEVEL, like standard-high"))?;
    let level = match level {
        "low" => Level::Low,
        "medium" => Level::Medium,
        "high" => Level::High,
        "ultra" => Level::Ultra,
        _ => bail!("{s}: the level is low, medium, high or ultra"),
    };
    Ok(match family {
        "standard" => Mode::Standard(level),
        "highbitrate" => Mode::HighBitrate(level),
        "streaming" => Mode::Streaming(level),
        "denoise" => Mode::Denoise(level),
        "deblur" => Mode::Deblur(level),
        _ => bail!("{s}: the family is standard, highbitrate, streaming, denoise or deblur"),
    })
}

pub fn mode_name(m: Mode) -> String {
    let level = |l: Level| format!("{l:?}").to_ascii_lowercase();
    match m {
        Mode::Bicubic => "bicubic".into(),
        Mode::Standard(l) => format!("standard-{}", level(l)),
        Mode::HighBitrate(l) => format!("highbitrate-{}", level(l)),
        Mode::Streaming(l) => format!("streaming-{}", level(l)),
        Mode::Denoise(l) => format!("denoise-{}", level(l)),
        Mode::Deblur(l) => format!("deblur-{}", level(l)),
    }
}

fn all_modes() -> Vec<Mode> {
    let mut v = vec![Mode::Bicubic];
    for f in [Mode::Standard, Mode::HighBitrate, Mode::Denoise, Mode::Deblur] {
        v.extend(Level::ALL.map(f));
    }
    v.extend([Mode::Streaming(Level::Medium), Mode::Streaming(Level::Ultra)]);
    v
}

fn colour(c: YuvColour) -> Colour {
    let matrix = match c.matrix {
        YuvMatrix::Bt601 => Matrix::Bt601,
        YuvMatrix::Bt709 => Matrix::Bt709,
        YuvMatrix::Bt2020 => Matrix::Bt2020,
    };
    Colour { matrix, full_range: c.full_range }
}

/// Puts a decoded frame into `dst` (RGBA in CUDA memory): straight from NVDEC's CUDA
/// memory where it's there, otherwise uploaded from the CPU through `staging`.
pub struct Feeder {
    sdk: &'static Sdk,
    staging: Option<Image>,
    pub on_gpu: Option<bool>,
}

impl Feeder {
    pub fn new(sdk: &'static Sdk) -> Self {
        Self { sdk, staging: None, on_gpu: None }
    }

    pub fn feed(&mut self, frame: &Frame, dst: &mut Image, stream: &Stream) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        if let Some(yuv) = &frame.yuv
            && let Some(cuda) = &yuv.cuda
        {
            let (pitch, ..) = sharpsight_core::gpu_share::nv12_layout(w, h);
            // SAFETY: the frame holds its CUDA memory (laid out by nv12_layout) while it's used.
            let src = unsafe { Image::nv12_view(self.sdk, cuda.pointer, w, h, pitch, colour(yuv.colour))? };
            self.on_gpu.get_or_insert(true);
            return src.transfer_to(dst, stream);
        }
        self.on_gpu.get_or_insert(false);
        let rgba = match &frame.yuv {
            Some(yuv) => yuv.to_rgba(w, h),
            None => frame.rgba.clone(),
        };
        let staging = match &mut self.staging {
            Some(s) if (s.width(), s.height()) == (w, h) => s,
            s => s.insert(Image::rgba_cpu(self.sdk, w, h)?),
        };
        // SAFETY: a tightly packed CPU image of w*h*4 bytes, which nothing else is using.
        unsafe {
            std::ptr::copy_nonoverlapping(
                rgba.as_ptr(),
                staging.pointer() as *mut u8,
                rgba.len().min((w * h * 4) as usize),
            )
        };
        staging.transfer_to(dst, stream)
    }
}

fn even(x: f32) -> u32 {
    ((x.round() as u32) / 2 * 2).max(2)
}

pub fn run(args: Bench) -> Result<()> {
    // An error is reported before the SDK's effects are dropped (their teardown can stall).
    run_inner(args).inspect_err(|e| {
        eprintln!("error: {e:#}");
    })
}

fn run_inner(args: Bench) -> Result<()> {
    let sdk = Sdk::get()?;
    let modes: Vec<Mode> = if args.mode.iter().any(|m| m == "all") {
        all_modes()
    } else {
        args.mode.iter().map(|m| parse_mode(m)).collect::<Result<_>>()?
    };
    let opts = DecodeOptions { yuv: true, cuda: true, hwdec: HwDecode::Auto, ..Default::default() };
    let mut source = FfmpegSource::open(&args.video, opts).context("opening the video")?;
    let info = source.info();
    let (w, h) = (info.width, info.height);
    println!("{w}x{h} at {:.2} fps", info.fps);
    if let Some(dir) = &args.png {
        std::fs::create_dir_all(dir)?;
    }
    let mut saved_source = false;
    let mut feeder = Feeder::new(sdk);
    for mode in modes {
        let (ow, oh) = match args.size {
            _ if !mode.scales() => (w, h),
            Some((ow, oh)) => (ow, oh),
            None => (even(w as f32 * args.scale), even(h as f32 * args.scale)),
        };
        let started = Instant::now();
        let stream = std::sync::Arc::new(Stream::new(sdk.cuda)?);
        let made = SuperRes::new(sdk, Image::rgba(sdk, w, h)?, Image::rgba(sdk, ow, oh)?, mode, args.strength, stream);
        let mut sr = match made {
            Ok(sr) => sr,
            Err(e) => {
                println!("{:<20} unavailable: {e:#}", mode_name(mode));
                continue;
            }
        };
        let load = started.elapsed();
        // Decoding runs ahead on its own thread; only converting and VSR are timed.
        log::debug!("rewinding");
        source.seek(0).inspect_err(|e| eprintln!("error: rewinding: {e:#}"))?;
        let mut times = Vec::with_capacity(args.frames);
        for i in 0..args.frames.max(1) {
            let Some(frame) = source.next_frame().inspect_err(|e| eprintln!("error: decoding: {e:#}"))? else { break };
            let first = i == 0;
            if first {
                log::debug!("got frame 0 (in CUDA memory: {})", frame.yuv.as_ref().is_some_and(|y| y.cuda.is_some()));
            }
            let t = Instant::now();
            let stream = sr.stream().clone();
            let stream = &*stream;
            feeder.feed(&frame, sr.input(), stream).inspect_err(|e| eprintln!("error: {e:#}"))?;
            if first {
                log::debug!("converted");
            }
            sr.run().inspect_err(|e| eprintln!("error: {e:#}"))?;
            if first {
                log::debug!("queued VSR");
            }
            sr.wait().inspect_err(|e| eprintln!("error: {e:#}"))?;
            if first {
                log::debug!("VSR done");
            }
            if i > 0 {
                // The first frame warms up.
                times.push(t.elapsed());
            }
            if i == 0
                && let Some(dir) = &args.png
            {
                if !saved_source {
                    let mut cpu = Image::rgba_cpu(sdk, w, h)?;
                    sr.input().transfer_to(&mut cpu, stream)?;
                    sr.wait()?;
                    save_png(&dir.join("source.png"), w, h, cpu.bytes())?;
                    saved_source = true;
                }
                let mut cpu = Image::rgba_cpu(sdk, ow, oh)?;
                sr.output().transfer_to(&mut cpu, stream)?;
                sr.wait()?;
                save_png(&dir.join(format!("{}.png", mode_name(mode))), ow, oh, cpu.bytes())?;
            }
        }
        let (mean, p95) = stats(&mut times);
        println!(
            "{:<20} {ow}x{oh}  {:6.2} ms/frame (95% under {:6.2}), loading {:.0} ms",
            mode_name(mode),
            ms(mean),
            ms(p95),
            ms(load)
        );
    }
    println!(
        "frames came {}",
        if feeder.on_gpu == Some(true) { "straight from NVDEC on the GPU" } else { "through the CPU" }
    );
    Ok(())
}

fn stats(times: &mut [Duration]) -> (Duration, Duration) {
    if times.is_empty() {
        return (Duration::ZERO, Duration::ZERO);
    }
    times.sort();
    let mean = times.iter().sum::<Duration>() / times.len() as u32;
    let p95 = times[(times.len() * 95 / 100).min(times.len() - 1)];
    (mean, p95)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn save_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    if rgba.len() != (w * h * 4) as usize {
        log::debug!("not saving {}: no pixels on the CPU", path.display());
        return Ok(());
    }
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(rgba)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_names_round_trip() {
        for m in all_modes() {
            assert_eq!(parse_mode(&mode_name(m)).unwrap(), m);
        }
        assert!(parse_mode("standard-huge").is_err());
    }
}
