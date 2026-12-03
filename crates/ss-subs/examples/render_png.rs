//! Draws a generated ASS script and an SRT-style event (with FFmpeg's header) to PNGs, over
//! a stand-in video picture, to check by eye.
//!
//! cargo run -p sharpsight-subs --example render_png -- OUT_DIR [FONT_FILE]
//!
//! Writes, at 1920x1080 (video filling the display) and at 3840x2160 (video pillarboxed in a
//! 5040x2160, 21:9, display): ass-*.png, srt-*.png, and srt-styled-*.png (with the player's
//! plain-text style override).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sharpsight_subs::{BitmapSubs, Frame, PlainStyle, Rect, Renderer, Settings, SourcePixels, SourceRect, Track};

const SCRIPT: &str = r"[Script Info]
Title: Sharpsight test script
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Liberation Sans,72,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,4,3,2,60,60,50,1
Style: Red,Liberation Serif,64,&H000000FF,&H000000FF,&H00FF0000,&H00000000,-1,0,0,0,100,100,0,0,1,5,0,8,60,60,60,1
Style: Box,Liberation Mono,48,&H0000FFFF,&H000000FF,&H00000000,&H80202020,0,0,0,0,100,100,0,0,3,12,0,7,40,40,40,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:05.00,Default,,0,0,0,,Dialogue with an {\i1}italic{\i0} word and {\b1}bold{\b0},\Na second line: café, naïve, Ελληνικά
Dialogue: 0,0:00:00.00,0:00:05.00,Red,,0,0,0,,Red text, blue outline (top)
Dialogue: 0,0:00:00.00,0:00:05.00,Box,,0,0,0,,Yellow on a translucent box
Dialogue: 1,0:00:00.00,0:00:05.00,Default,,0,0,0,,{\pos(1500,520)\frz15\c&H00FF00&\3c&H000080&\blur2\fs80}Rotated green sign
Dialogue: 1,0:00:00.00,0:00:05.00,Default,,0,0,0,,{\pos(400,500)\c&HFF8000&\alpha&H40&\bord0\shad0\p1}m 0 0 l 300 0 300 200 0 200{\p0}
Dialogue: 2,0:00:00.00,0:00:05.00,Default,,0,0,0,,{\pos(550,560)\c&HFFFFFF&\3c&H000000&\fs60}Over a shape
";

fn main() -> Result<()> {
    env_logger_lite();
    let mut args = std::env::args().skip(1);
    let out = PathBuf::from(args.next().context("usage: render_png OUT_DIR [FONT_FILE]")?);
    let font = args.next().map(PathBuf::from);
    std::fs::create_dir_all(&out)?;
    let lib = sharpsight_subs::Library::get()?;
    println!("libass {} from {}", lib.version_string(), lib.path.display());

    for (display, video, tag) in [
        ((1920, 1080), Rect::new(0, 0, 1920, 1080), "1080p"),
        ((5040, 2160), Rect::new(600, 0, 3840, 2160), "4k-in-21x9"),
    ] {
        let mut r = Renderer::new()?;
        if let Some(f) = &font {
            let data = std::fs::read(f).with_context(|| format!("reading {}", f.display()))?;
            r.add_font(&f.file_name().unwrap().to_string_lossy(), &data)?;
        }
        r.set_frame(display.0, display.1, video);
        r.set_storage_size(1920, 1080);

        let ass = Track::from_file(&r, SCRIPT.as_bytes())?;
        let t = std::time::Instant::now();
        let frame = r.render(&ass, 1.0).context("the first render should give a frame")?.clone();
        println!("{tag} ass: {} bitmaps in {:?}: {}", frame.bitmaps.len(), t.elapsed(), describe(&frame));
        assert!(r.render(&ass, 1.5).is_none(), "nothing changed, so no new frame");
        save(&out.join(format!("ass-{tag}.png")), &frame, video)?;

        // As FFmpeg hands on a converted SRT line: its default header, then the event.
        let mut srt = Track::plain(&r)?;
        srt.add_event("0,0,Default,,0,0,0,,{\\i1}Converted SRT{\\i0} line one\\Nline two, with ünïcödé", 0.5, 3.0);
        srt.add_event("0,0,Default,,0,0,0,,This is a duplicate ReadOrder and is dropped", 0.5, 3.0);
        let frame = r.render(&srt, 1.0).context("a frame for the SRT line")?.clone();
        println!("{tag} srt: {}", describe(&frame));
        save(&out.join(format!("srt-{tag}.png")), &frame, video)?;

        r.set_settings(Settings {
            scale: 1.2,
            raise: 5.0,
            plain_style: Some(PlainStyle {
                font: "Liberation Serif".into(),
                primary: [255, 230, 0, 255],
                outline: [40, 0, 80, 255],
                outline_width: 4.0,
                bold: true,
                ..PlainStyle::default()
            }),
            ..Settings::default()
        });
        let frame = r.render(&srt, 1.0).context("a frame with the new style")?.clone();
        println!("{tag} srt styled: {}", describe(&frame));
        save(&out.join(format!("srt-styled-{tag}.png")), &frame, video)?;

        srt.clear();
        let cleared = r.render(&srt, 1.0).context("a frame after clearing")?;
        assert!(cleared.is_empty(), "no events after clear()");
        srt.add_event("0,0,Default,,0,0,0,,Fed again after a seek", 0.5, 3.0);
        assert!(!r.render(&srt, 1.0).context("a frame after refeeding")?.is_empty());

        // A PGS-style picture on a 1920x1080 canvas: a gradient-edged white bar.
        let (w, h) = (600u32, 80u32);
        let px: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let edge = x.min(w - 1 - x).min(y).min(h - 1 - y).min(10);
                [255, (x * 255 / w) as u8, 64, (edge * 255 / 10) as u8]
            })
            .collect();
        let rect =
            SourceRect { x: 660, y: 950, w, h, pixels: SourcePixels::Rgba { data: &px, stride: w as usize * 4 } };
        let bitmaps = BitmapSubs::default().place(1920, 1080, display.0, display.1, video, &[rect]);
        let frame = Frame { width: display.0, height: display.1, bitmaps };
        println!("{tag} pgs: {}", describe(&frame));
        save(&out.join(format!("pgs-{tag}.png")), &frame, video)?;
    }
    Ok(())
}

fn describe(f: &Frame) -> String {
    f.bitmaps.iter().map(|b| format!("{}x{}@{},{}", b.w, b.h, b.x, b.y)).collect::<Vec<_>>().join(" ")
}

/// Blends the frame over a stand-in picture (a grey gradient in the video rect, black bars).
fn save(path: &Path, frame: &Frame, video: Rect) -> Result<()> {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let (vx, vy) = (x as i32 - video.x, y as i32 - video.y);
            if vx >= 0 && vy >= 0 && (vx as u32) < video.w && (vy as u32) < video.h {
                let g = (60 + vx as u32 * 120 / video.w) as u8;
                let b = (80 + vy as u32 * 100 / video.h) as u8;
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[g, g, b]);
            }
        }
    }
    for b in &frame.bitmaps {
        for by in 0..b.h as usize {
            for bx in 0..b.w as usize {
                let (x, y) = (b.x as usize + bx, b.y as usize + by);
                let s = &b.rgba[(by * b.w as usize + bx) * 4..][..4];
                let d = &mut rgb[(y * w + x) * 3..][..3];
                for c in 0..3 {
                    // Premultiplied over: src + dst * (1 - a).
                    d[c] = (s[c] as u32 + d[c] as u32 * (255 - s[3] as u32) / 255).min(255) as u8;
                }
            }
        }
    }
    let file = std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header()?.write_image_data(&rgb)?;
    println!("wrote {}", path.display());
    Ok(())
}

/// libass's warnings to stderr, without pulling in a logger crate.
fn env_logger_lite() {
    struct L;
    impl log::Log for L {
        fn enabled(&self, m: &log::Metadata) -> bool {
            m.level() <= log::Level::Info
        }
        fn log(&self, r: &log::Record) {
            if self.enabled(r.metadata()) {
                eprintln!("[{}] {}", r.level(), r.args());
            }
        }
        fn flush(&self) {}
    }
    static LOGGER: L = L;
    let _ = log::set_logger(&LOGGER).map(|()| log::set_max_level(log::LevelFilter::Info));
}
