//! `sharpsight engine-test`: plays a file without a window, through the same engine and
//! clock as the player, and prints the panel's readouts. For checking on machines (or
//! sessions) with no screen.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::engine::{self, Command, EngineEvent};
use crate::player::Player;
use crate::settings::{Enhance, OutputSize, RestoreKind};
use crate::source::{Source, ffmpeg::FfmpegSource};
use crate::stats::Stats;

#[derive(clap::Args)]
pub struct EngineTest {
    file: PathBuf,
    /// How long to play, in seconds.
    #[arg(long = "for", default_value_t = 5.0, id = "for")]
    play_for: f64,
    /// The size shown at.
    #[arg(long, default_value = "2560x1440")]
    size: String,
    #[arg(long)]
    off: bool,
    /// The upscaling mode, as bench takes it: standard-high, streaming-medium, bicubic...
    #[arg(long, value_parser = crate::bench::parse_mode)]
    upscale: Option<sharpsight_vfx::Mode>,
    #[arg(long)]
    denoise: bool,
    #[arg(long)]
    compare: bool,
    /// Pause half-way, change a setting, and check the paused frame is redone.
    #[arg(long)]
    pause_test: bool,
    /// Seek here half-way through.
    #[arg(long)]
    seek: Option<f64>,
    /// Save the last enhanced frame as a PNG.
    #[arg(long)]
    png: Option<PathBuf>,
    /// Deinterlacing: auto, off or always.
    #[arg(long, default_value = "auto")]
    deint: String,
    /// Don't look for film (deinterlace it as video).
    #[arg(long)]
    no_film: bool,
    /// Interlaced video at the frame rate, not the field rate.
    #[arg(long)]
    frame_rate: bool,
    /// Deinterlace without motion compensation.
    #[arg(long)]
    no_mc: bool,
    /// Frame generation, at this quality: low, medium or high.
    #[arg(long)]
    frame_gen: Option<String>,
    /// Sharpsight's own frame generation, not NVIDIA's.
    #[arg(long, requires = "frame_gen")]
    own_frame_gen: bool,
    /// Recover detail, 0 to 1.
    #[arg(long, default_value_t = 0.0)]
    recover: f32,
    /// The display's refresh rate, Hz (for frame generation).
    #[arg(long, default_value_t = 120.0)]
    hz: f64,
    /// Let Auto choose the level and frame generation quality.
    #[arg(long)]
    auto: bool,
    /// Don't tell the engine where playback is (so it never passes over late frames).
    #[arg(long)]
    no_catch_up: bool,
    /// Play it this many times over, a fresh engine each (as opening videos one after
    /// another does), printing the GPU's free memory after each.
    #[arg(long, default_value_t = 1)]
    times: u32,
    /// Half-way through, show it this much narrower (as opening the panel does), pixels.
    #[arg(long, default_value_t = 0)]
    narrow: u32,
    /// Start from the saved settings' enhancement (settings.toml) instead of the defaults.
    #[arg(long)]
    saved: bool,
    /// SDR video made HDR, as for an HDR display (1000 nits, SDR white 203): `ours` or
    /// `rtx`. --png then saves the PQ signal as it is, 8 bits of each 10.
    #[arg(long)]
    hdr: Option<String>,
}

pub fn run(a: EngineTest) -> Result<()> {
    let free_mb = || {
        sharpsight_cuda::Cuda::get()
            .and_then(|c| c.memory_info())
            .map_or("?".to_string(), |(free, total)| format!("{} of {} MB free", free >> 20, total >> 20))
    };
    for i in 0..a.times.max(1) {
        run_once(&a)?;
        if a.times > 1 {
            println!("after run {}: {}", i + 1, free_mb());
        }
    }
    Ok(())
}

fn run_once(a: &EngineTest) -> Result<()> {
    let (w, h) = a
        .size
        .split_once('x')
        .map(|(w, h)| (w.parse().unwrap_or(2560), h.parse().unwrap_or(1440)))
        .unwrap_or((2560, 1440));
    let (source, _demuxer) = FfmpegSource::open(&a.file)?;
    let info = source.info();
    println!("video {}x{} {:.3} fps {} aspect {:.3}", info.width, info.height, info.fps, info.codec, info.aspect);
    let base = if a.saved { crate::settings::Settings::load().enhance } else { Enhance::default() };
    let mut enhance = Enhance { enabled: !a.off, output: OutputSize::Fit, ..base };
    if let Some(m) = a.upscale {
        use crate::settings::Family;
        use sharpsight_vfx::Mode;
        let (family, level) = match m {
            Mode::Standard(l) => (Family::Standard, Some(l)),
            Mode::HighBitrate(l) => (Family::HighBitrate, Some(l)),
            Mode::Streaming(l) => (Family::Streaming, Some(l)),
            Mode::Bicubic => (Family::Bicubic, None),
            Mode::Denoise(_) | Mode::Deblur(_) => anyhow::bail!("--upscale takes an upscaling mode"),
        };
        enhance.upscale.upscaler = crate::settings::Upscaler::Vsr;
        enhance.upscale.family = family;
        if let Some(l) = level {
            enhance.upscale.level = l;
        }
    }
    enhance.auto = a.auto;
    enhance.upscale.recover = a.recover;
    if a.denoise {
        enhance.restore.kind = RestoreKind::Denoise;
    }
    if let Some(q) = &a.frame_gen {
        enhance.frame_gen.enabled = true;
        enhance.frame_gen.quality = sharpsight_vfx::FrameGenQuality::parse(q)
            .ok_or_else(|| anyhow::anyhow!("--frame-gen takes low, medium or high"))?;
        enhance.frame_gen.ours = a.own_frame_gen;
    }
    if let Some(h) = &a.hdr {
        enhance.hdr.enabled = true;
        enhance.hdr.ours = match h.as_str() {
            "ours" => true,
            "rtx" => false,
            _ => anyhow::bail!("--hdr takes ours or rtx"),
        };
    }
    enhance.upscale.for_engine();
    let engine = engine::start(Box::new(source), enhance.clone(), Some((w, h)), None, || {});
    engine.send(Command::Compare(a.compare));
    let hdr = a.hdr.is_some().then_some((1000.0, 203.0));
    engine.send(Command::Screen(engine::Screen { refresh_hz: a.hz, hdr, ..Default::default() }));
    let mode = match a.deint.as_str() {
        "off" => crate::settings::DeintMode::Off,
        "always" => crate::settings::DeintMode::Always,
        _ => crate::settings::DeintMode::Auto,
    };
    engine.send(Command::Deinterlace(crate::settings::Deinterlace {
        mode,
        film: !a.no_film,
        field_rate: !a.frame_rate,
        motion: !a.no_mc,
        ..Default::default()
    }));
    engine.send(Command::Play(true));
    let mut player = Player::new(info.fps);
    player.playing = true;
    player.clock.run(true);
    let mut stats = Stats::default();
    let start = Instant::now();
    let mut last_print = Instant::now();
    let mut paused_at: Option<f64> = None;
    let mut refreshes = 0;
    let mut seeked = false;
    let mut narrowed = false;
    let mut last_rgba: Option<(u32, u32, Vec<u8>)> = None;
    let mut last_info = None;
    // Frames made, and the gaps between them (ms, rounded), for checking cadence.
    let (mut made, mut last_pts, mut gaps) = (0u32, None::<f64>, std::collections::BTreeMap::<i64, u32>::new());
    let mut notes = Vec::<String>::new();
    while start.elapsed().as_secs_f64() < a.play_for {
        while let Ok(ev) = engine.events.try_recv() {
            match ev {
                EngineEvent::Frame(out) => {
                    if !out.generated {
                        stats.processed(out.info.stages);
                        stats.dropped += u64::from(out.info.skipped);
                    }
                    made += 1;
                    if let Some(p) = last_pts.replace(out.pts)
                        && !out.refresh
                    {
                        *gaps.entry(((out.pts - p) * 1000.0).round() as i64).or_default() += 1;
                    }
                    if let Some(n) = &out.info.fields
                        && notes.last().is_none_or(|l| **l != **n)
                    {
                        println!("fields at {:.3}: {n}", out.pts);
                        notes.push(n.to_string());
                    }
                    last_info = Some(out.info.clone());
                    if out.refresh
                        && let Some(p) = paused_at
                    {
                        refreshes += 1;
                        println!("refreshed paused frame at {:.3} (paused on {p:.3})", out.pts);
                    }
                    if let Some(stale) = player.push(*out) {
                        let _ = engine.free.send(stale.slot);
                    }
                }
                EngineEvent::End { serial } => player.end(serial),
                EngineEvent::Error(e) => anyhow::bail!("engine: {e}"),
            }
        }
        let tick = player.tick();
        if !a.no_catch_up {
            let playing = player.playing && !player.awaiting() && player.clock.running;
            engine.playhead.set(playing.then(|| (player.serial, player.clock.now())));
        }
        stats.dropped += tick.dropped;
        stats.late += tick.late;
        for o in tick.done {
            let _ = engine.free.send(o.slot);
        }
        if tick.show
            && let Some(cur) = &mut player.current
        {
            if a.png.is_some()
                && let Some(e) = &cur.slot.enhanced
            {
                let row = e.width as usize * 4;
                let mut px = Vec::with_capacity(row * e.height as usize);
                let bytes = e.pixels.host().expect("--png keeps frames in system memory");
                for y in 0..e.height as usize {
                    let line = &bytes[y * e.pitch..y * e.pitch + row];
                    if e.pixel == engine::Pixel::Rgb10a2 {
                        // R in the low bits; 8 bits of each 10, as they are (PQ, say).
                        for p in line.as_chunks::<4>().0 {
                            let v = u32::from_le_bytes(*p);
                            px.extend_from_slice(&[(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8, 255]);
                        }
                    } else {
                        px.extend_from_slice(line);
                    }
                }
                last_rgba = Some((e.width, e.height, px));
            }
            let _ = engine.free.send(std::mem::take(&mut cur.slot));
            if player.playing {
                stats.shown();
            }
        }
        if player.finished() {
            println!("reached the end");
            break;
        }
        let t = start.elapsed().as_secs_f64();
        if a.pause_test && paused_at.is_none() && t > a.play_for / 2.0 {
            player.playing = false;
            player.clock.run(false);
            engine.send(Command::Play(false));
            let pts = player.current.as_ref().map_or(0.0, |c| c.pts);
            paused_at = Some(pts);
            enhance.upscale.level = sharpsight_vfx::Level::Low;
            engine.send(Command::Enhance(enhance.clone()));
            let (serial, stale) = player.restart();
            for o in stale {
                let _ = engine.free.send(o.slot);
            }
            engine.send(Command::Refresh { pts, serial });
            println!("paused at {pts:.3}, changed the level");
        }
        if a.narrow > 0 && !narrowed && t > a.play_for / 2.0 {
            narrowed = true;
            engine.send(Command::Target(w.saturating_sub(a.narrow).max(64), h));
        }
        if let Some(s) = a.seek
            && !seeked
            && t > a.play_for / 2.0
        {
            seeked = true;
            let (serial, stale) = player.restart();
            for o in stale {
                let _ = engine.free.send(o.slot);
            }
            player.clock.set(s);
            engine.send(Command::Seek { secs: s, serial, before: None });
            println!("seek to {s}");
        }
        if last_print.elapsed() >= Duration::from_secs(1) {
            last_print = Instant::now();
            let s = stats.summary();
            let f =
                |t: Option<crate::stats::Timing>| t.map_or("-".to_string(), |t| format!("{:.2}/{:.2}", t.mean, t.p95));
            println!(
                "pos {:7.3} behind {:5.0} ms fps {:5.1} | decode {} upload {} shrink {} denoise {} deblur {} skin {} steady {} convert {} restore {} upscale {} readback {} framegen {} | gpu {} | dropped {} late {}",
                player.position(),
                (player.clock.now() - player.position()) * 1000.0,
                s.fps,
                f(s.decode),
                f(s.upload),
                f(s.shrink),
                f(s.denoise),
                f(s.deblur),
                f(s.skin),
                f(s.steady),
                f(s.convert),
                f(s.restore),
                f(s.upscale),
                f(s.readback),
                f(s.framegen),
                f(s.gpu),
                stats.dropped,
                stats.late
            );
            if let Some(n) = last_info.as_ref().and_then(|i| i.framegen.as_deref()) {
                println!("  frame generation: {n}");
            }
            if let Some(n) = last_info.as_ref().and_then(|i| i.auto.as_deref()) {
                println!("  auto: {n}");
            }
            if let Some(i) = &last_info {
                println!(
                    "  {:?} | {} | {} | out {}x{} | vsr error {:?} | fields {} ms {}, {} fps",
                    i.path,
                    i.format,
                    i.chain,
                    i.output_size.0,
                    i.output_size.1,
                    i.vsr_error,
                    i.fields.as_deref().unwrap_or("-"),
                    f(s.deint),
                    i.rate.map_or("-".into(), |r| format!("{r:.3}"))
                );
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    println!("frames made {made}; gaps (ms: count) {gaps:?}");
    if a.pause_test {
        println!("refreshes while paused: {refreshes}");
        anyhow::ensure!(refreshes >= 1, "the paused frame wasn't redone");
    }
    if let (Some(p), Some((w, h, px))) = (&a.png, last_rgba) {
        save_png(p, w, h, &px)?;
        println!("wrote {}x{} to {}", w, h, p.display());
    }
    Ok(())
}

pub fn save_png(p: &std::path::Path, w: u32, h: u32, px: &[u8]) -> Result<()> {
    let file = std::fs::File::create(p)?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.write_header()?.write_image_data(px)?;
    Ok(())
}
