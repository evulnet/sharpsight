//! `sharpsight bench`: runs Video Super Resolution over a video's frames and reports how
//! long each mode takes, optionally saving a frame before and after.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sharpsight_vfx::{FrameGen, FrameGenQuality, Level, Mode, Sdk, Stream, SuperRes};

use crate::engine::{Converter, Plane, read_back};
use crate::source::ffmpeg::FfmpegSource;
use crate::source::{DecodePath, Next, Picture, Source};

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
    /// Time frame generation (an in-between of each two frames, at the video's size) at
    /// these qualities instead: low, medium, high.
    #[arg(long, value_delimiter = ',')]
    pub frame_gen: Vec<String>,
    /// Colour upsampled along luma's edges as it's converted.
    #[arg(long)]
    pub cfl: bool,
    /// Debanding as it's converted, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    pub deband: f32,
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
    let (mut source, _demuxer) = FfmpegSource::open(&args.video).context("opening the video")?;
    let info = source.info();
    let (w, h) = (info.width, info.height);
    println!("{w}x{h} at {:.2} fps, {}", info.fps, info.codec);
    if let Some(dir) = &args.png {
        std::fs::create_dir_all(dir)?;
    }
    let mut saved_source = false;
    let mut conv = Converter::new(sdk.cuda)?;
    let stream = std::sync::Arc::new(Stream::new(sdk.cuda)?);
    if !args.frame_gen.is_empty() {
        for q in &args.frame_gen {
            let Some(quality) = FrameGenQuality::parse(q) else {
                bail!("frame generation qualities are low, medium and high")
            };
            time_frame_gen(sdk, &mut source, &mut conv, &stream, quality, &args)?;
        }
        return Ok(());
    }
    // Converting alone, the same frame over and over (decoding's not in it).
    {
        source.seek(0.0).context("rewinding")?;
        let Some(first) = next_picture(&mut source)? else { bail!("the video has no frames") };
        convert(&mut conv, &first, &stream, &args)?;
        let mut times = Vec::with_capacity(args.frames);
        for _ in 0..args.frames.max(1) {
            let t = Instant::now();
            convert(&mut conv, &first, &stream, &args)?;
            times.push(t.elapsed());
        }
        let (mean, p95) = stats(&mut times);
        println!("{:<20} {w}x{h}  {:6.2} ms/frame (95% under {:6.2})", "convert", ms(mean), ms(p95));
    }
    for mode in modes {
        let (ow, oh) = match args.size {
            _ if !mode.scales() => (w, h),
            Some((ow, oh)) => (ow, oh),
            None => (even(w as f32 * args.scale), even(h as f32 * args.scale)),
        };
        // Rewind and convert the first frame, so VSR is built on the plane it'll read.
        source.seek(0.0).context("rewinding")?;
        let Some(first) = next_picture(&mut source)? else { bail!("the video has no frames") };
        convert(&mut conv, &first, &stream, &args)?;
        let input = conv.rgba.as_ref().expect("converted");
        let output = Plane::new(sdk.cuda, ow, oh)?;
        let started = Instant::now();
        let made = SuperRes::new(sdk, input.view(sdk)?, output.view(sdk)?, mode, args.strength, stream.clone());
        let mut sr = match made {
            Ok(sr) => sr,
            Err(e) => {
                println!("{:<20} unavailable: {e:#}", mode_name(mode));
                continue;
            }
        };
        let load = started.elapsed();
        // Decoding runs ahead on its own thread; only converting and VSR are timed.
        let mut times = Vec::with_capacity(args.frames);
        let mut pic = Some(first);
        for i in 0..args.frames.max(1) {
            let Some(p) = pic.take().map_or_else(|| next_picture(&mut source), |p| Ok(Some(p)))? else { break };
            let t = Instant::now();
            if convert(&mut conv, &p, &stream, &args)? {
                bail!("the video changed size part-way");
            }
            sr.run()?;
            sr.wait()?;
            if i > 0 {
                // The first frame warms up.
                times.push(t.elapsed());
            }
            if i == 0
                && let Some(dir) = &args.png
            {
                if !saved_source {
                    save(&dir.join("source.png"), sdk, &stream, conv.rgba.as_ref().expect("converted"))?;
                    saved_source = true;
                }
                save(&dir.join(format!("{}.png", mode_name(mode))), sdk, &stream, &output)?;
            }
        }
        drop(sr);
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
        match source.path() {
            DecodePath::Gpu if cfg!(target_os = "macos") => "from VideoToolbox, read in shared memory".to_string(),
            DecodePath::Gpu => "straight from NVDEC on the GPU".to_string(),
            DecodePath::Cpu { reason } => format!("through the CPU ({reason})"),
        }
    );
    Ok(())
}

fn time_frame_gen(
    sdk: &'static Sdk,
    source: &mut FfmpegSource,
    conv: &mut Converter,
    stream: &std::sync::Arc<Stream>,
    quality: FrameGenQuality,
    args: &Bench,
) -> Result<()> {
    source.seek(0.0).context("rewinding")?;
    let info = source.info();
    let plane = || Plane::new(sdk.cuda, info.width, info.height);
    let (previous, current, output) = (plane()?, plane()?, plane()?);
    let started = Instant::now();
    let mut fg =
        FrameGen::new(sdk, previous.view(sdk)?, current.view(sdk)?, output.view(sdk)?, quality, stream.clone())?;
    let load = started.elapsed();
    let mut times = Vec::with_capacity(args.frames);
    for i in 0..args.frames.max(3) {
        let Some(p) = next_picture(source)? else { break };
        convert(conv, &p, stream, args)?;
        previous.copy_from(&current, stream)?;
        current.copy_from(conv.rgba.as_ref().expect("converted"), stream)?;
        stream.sync()?;
        if i == 0 {
            continue;
        }
        let t = Instant::now();
        fg.run_at(0.5)?;
        stream.sync()?;
        if i > 1 {
            times.push(t.elapsed());
        }
        if i == 1
            && let Some(dir) = &args.png
        {
            std::fs::create_dir_all(dir)?;
            let name = |n: &str| dir.join(format!("framegen-{}-{n}.png", quality.name().to_lowercase()));
            save(&name("0"), sdk, stream, &previous)?;
            save(&name("half"), sdk, stream, &output)?;
            save(&name("1"), sdk, stream, &current)?;
        }
    }
    drop(fg);
    let (mean, p95) = stats(&mut times);
    println!(
        "framegen-{:<10} {}x{}  {:6.2} ms/frame (95% under {:6.2}), loading {:.0} ms",
        quality.name().to_lowercase(),
        info.width,
        info.height,
        ms(mean),
        ms(p95),
        ms(load)
    );
    Ok(())
}

fn next_picture(source: &mut FfmpegSource) -> Result<Option<Picture>> {
    loop {
        match source.next()? {
            Next::Picture(p) => return Ok(Some(p)),
            Next::Wait => continue,
            Next::End => return Ok(None),
        }
    }
}

/// Converts `pic` into the converter's RGBA plane, finished before returning. True if the
/// plane was made anew.
fn convert(conv: &mut Converter, pic: &Picture, stream: &Stream, args: &Bench) -> Result<bool> {
    let (ptrs, pitches, _) = conv.upload(pic, stream)?;
    let target = sharpsight_cuda::kernels::Target {
        chroma_from_luma: if args.cfl { 1.0 } else { 0.0 },
        deband: args.deband,
        ..sharpsight_cuda::kernels::Target::SDR
    };
    let fresh =
        conv.convert(&pic.layout, &ptrs, &pitches, stream, &target, crate::engine::Pixel::Rgba8, pic.layout.colours)?;
    stream.sync()?;
    Ok(fresh)
}

fn save(path: &Path, sdk: &'static Sdk, stream: &Stream, plane: &Plane) -> Result<()> {
    let rgba = read_back(sdk.cuda, stream, plane, None, &mut None)?;
    stream.sync()?;
    let row = rgba.width as usize * 4;
    let px: Vec<u8> = rgba
        .pixels
        .host()
        .expect("read to system memory")
        .chunks(rgba.pitch)
        .take(rgba.height as usize)
        .flat_map(|r| &r[..row])
        .copied()
        .collect();
    save_png(path, rgba.width, rgba.height, &px)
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

/// Tries VSR (and TrueHDR) with each input and output pixel format, printing which load and run.
pub fn probe() -> Result<()> {
    use sharpsight_vfx::{Image, Mode, Pixels, SuperRes, TrueHdr};
    let sdk = Sdk::get()?;
    let stream = std::sync::Arc::new(Stream::new(sdk.cuda)?);
    let all = [Pixels::Rgba8, Pixels::Bgra8, Pixels::Rgb10A2, Pixels::Rgba16, Pixels::RgbaF16, Pixels::RgbaF32];
    for mode in [Mode::Standard(sharpsight_vfx::Level::High), Mode::Denoise(sharpsight_vfx::Level::High)] {
        for i in all {
            for o in all {
                let (ow, oh) = if mode.scales() { (1280, 720) } else { (640, 360) };
                let r = (|| -> Result<()> {
                    let input = Image::gpu(sdk, 640, 360, i)?;
                    let output = Image::gpu(sdk, ow, oh, o)?;
                    let mut sr = SuperRes::new(sdk, input, output, mode, 1.0, stream.clone())?;
                    sr.run()?;
                    sr.wait()
                })();
                println!("VSR {mode:?} {i:?} -> {o:?}: {}", r.map_or_else(|e| format!("no ({e:#})"), |_| "yes".into()));
            }
        }
    }
    for i in all {
        for o in all {
            let r = (|| -> Result<()> {
                let input = Image::gpu(sdk, 640, 360, i)?;
                let output = Image::gpu(sdk, 640, 360, o)?;
                let mut t = TrueHdr::new(sdk, input, output, Default::default(), stream.clone())?;
                t.run()?;
                t.wait()
            })();
            println!("TrueHDR {i:?} -> {o:?}: {}", r.map_or_else(|e| format!("no ({e:#})"), |_| "yes".into()));
        }
    }
    Ok(())
}
