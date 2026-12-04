//! The system's fonts for what egui's own don't cover (Japanese, Chinese and Korean, and
//! symbols), so file names, track names and chapters in them show as text, not boxes.
//! Nothing's shipped: the fonts are the system's, read at start, the first found of each.

use std::path::{Path, PathBuf};

/// For each script, the files tried in turn (and the face in a collection).
fn candidates() -> Vec<Vec<(PathBuf, u32)>> {
    #[cfg(windows)]
    {
        let dir = std::env::var_os("WINDIR").map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from).join("Fonts");
        let f = |name: &str| (dir.join(name), 0);
        vec![
            // Japanese (its kanji first, so they're drawn the Japanese way).
            vec![f("YuGothM.ttc"), f("meiryo.ttc"), f("msgothic.ttc")],
            // Chinese (simplified; traditional comes from it and the Japanese).
            vec![f("msyh.ttc"), f("simsun.ttc")],
            vec![f("malgun.ttf")],
            vec![f("seguisym.ttf")],
        ]
    }
    #[cfg(not(windows))]
    {
        let f = |p: &str| (PathBuf::from(p), 0);
        vec![
            vec![
                f("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
                f("/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc"),
                f("/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"),
                f("/usr/share/fonts/opentype/noto/NotoSansCJKjp-Regular.otf"),
                f("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf"),
                f("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"),
                f("/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf"),
            ],
            vec![f("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")],
            vec![f("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")],
        ]
    }
}

fn read(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok().filter(|b| b.len() > 1024)
}

/// egui's fonts, with the system's after them for what they lack.
pub fn install(ctx: &egui::Context) {
    let started = std::time::Instant::now();
    let mut defs = egui::FontDefinitions::default();
    let mut added = Vec::new();
    for (i, files) in candidates().into_iter().enumerate() {
        let Some((path, index, bytes)) = files.into_iter().find_map(|(p, ix)| read(&p).map(|b| (p, ix, b))) else {
            continue;
        };
        let name = format!("system-{i}");
        let mut data = egui::FontData::from_owned(bytes);
        data.index = index;
        defs.font_data.insert(name.clone(), std::sync::Arc::new(data));
        for family in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            defs.families.entry(family).or_default().push(name.clone());
        }
        added.push(path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
    }
    log::debug!("fonts added: {} ({} ms)", added.join(", "), started.elapsed().as_millis());
    if !added.is_empty() {
        ctx.set_fonts(defs);
    }
}
