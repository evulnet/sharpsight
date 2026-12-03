//! Renders through libass, if it's installed (the test says so and passes if it isn't).

use sharpsight_subs::{Library, Rect, Renderer, Settings, Track};

fn renderer() -> Option<Renderer> {
    match Library::get() {
        Ok(_) => Some(Renderer::new().expect("libass loaded but a renderer couldn't be made")),
        Err(e) => {
            eprintln!("skipping: {e:#}");
            None
        }
    }
}

const SCRIPT: &str = "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n[V4+ Styles]\n\
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, \
Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, \
MarginV, Encoding\n\
Style: Red,sans-serif,80,&H000000FF,&H000000FF,&H000000FF,&H00000000,0,0,0,0,100,100,0,0,1,0,0,2,10,10,40,1\n\n\
[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
Dialogue: 0,0:00:01.00,0:00:02.00,Red,,0,0,0,,HHHH\n";

#[test]
fn renders_an_ass_file_in_its_colours() {
    let Some(mut r) = renderer() else { return };
    r.set_frame(1920, 1080, Rect::new(0, 0, 1920, 1080));
    let track = Track::from_file(&r, SCRIPT.as_bytes()).unwrap();
    assert!(r.render(&track, 0.5).unwrap().is_empty(), "nothing before the event starts");
    let frame = r.render(&track, 1.5).unwrap().clone();
    assert_eq!(frame.bitmaps.len(), 1);
    let b = &frame.bitmaps[0];
    assert!(b.y > 900 && b.y + b.h as i32 <= 1040, "bottom aligned with a 40px margin: {b:?}");
    let opaque: Vec<&[u8; 4]> = b.rgba.as_chunks::<4>().0.iter().filter(|p| p[3] == 255).collect();
    assert!(!opaque.is_empty());
    assert!(opaque.iter().all(|p| **p == [255, 0, 0, 255]), "solid pixels are pure red");
    // Premultiplied: colour never exceeds alpha.
    assert!(b.rgba.as_chunks::<4>().0.iter().all(|p| p[0] <= p[3] && p[1] == 0 && p[2] == 0));
    assert!(r.render(&track, 1.6).is_none(), "unchanged");
    assert!(r.render(&track, 2.5).unwrap().is_empty(), "the event has ended");
}

#[test]
fn plain_text_events_and_overrides() {
    let Some(mut r) = renderer() else { return };
    r.set_frame(1920, 1080, Rect::new(0, 0, 1920, 1080));
    let mut track = Track::plain(&r).unwrap();
    track.add_event("0,0,Default,,0,0,0,,Hello", 1.0, 1.0);
    let plain = r.render(&track, 1.5).unwrap().bitmaps[0].clone();

    r.set_settings(Settings { scale: 2.0, ..Settings::default() });
    let big = r.render(&track, 1.5).expect("settings changed, so a new frame").bitmaps[0].clone();
    assert!(big.h > plain.h * 3 / 2, "{} vs {}", big.h, plain.h);

    r.set_settings(Settings { raise: 20.0, ..Settings::default() });
    let raised = r.render(&track, 1.5).unwrap().bitmaps[0].clone();
    assert!(raised.y < plain.y - 150, "{} vs {}", raised.y, plain.y);

    track.clear();
    assert!(r.render(&track, 1.5).unwrap().is_empty());
    track.add_event("0,0,Default,,0,0,0,,Hello", 1.0, 1.0);
    assert!(!r.render(&track, 1.5).unwrap().is_empty(), "the same ReadOrder is taken again after clear()");
}

#[test]
fn black_bars_are_used_only_when_asked() {
    let Some(mut r) = renderer() else { return };
    // A 2.39:1 picture letterboxed in 16:9.
    let video = Rect::new(0, 138, 1920, 804);
    r.set_frame(1920, 1080, video);
    let mut track = Track::plain(&r).unwrap();
    track.add_event("0,0,Default,,0,0,0,,Hello", 0.0, 10.0);
    let inside = r.render(&track, 1.0).unwrap().bitmaps[0].clone();
    assert!(inside.y + inside.h as i32 <= 942);
    r.set_settings(Settings { in_black_bars: true, ..Settings::default() });
    let bars = r.render(&track, 1.0).unwrap().bitmaps[0].clone();
    assert!(bars.y + bars.h as i32 > 942, "{bars:?}");
}
