//! External subtitle files that go with a video: `Movie.srt`, `Movie.en.srt`,
//! `Movie.eng.forced.srt`, `Movie.English.sdh.srt`, `Movie.pt-BR.srt`, and the same in a
//! "Subs" or "Subtitles" folder, including the `Subs/Movie/2_English.srt` layout.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use crate::language::{self, LangCode};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Srt,
    Ass,
    Ssa,
    WebVtt,
    /// Blu-ray PGS (.sup).
    Pgs,
    /// DVD VobSub: the .idx, with its .sub beside it.
    VobSub,
}

impl Format {
    fn from_extension(ext: &str) -> Option<Self> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "srt" => Self::Srt,
            "ass" => Self::Ass,
            "ssa" => Self::Ssa,
            "vtt" => Self::WebVtt,
            "sup" => Self::Pgs,
            "idx" => Self::VobSub,
            _ => return None,
        })
    }

    pub fn is_text(self) -> bool {
        !matches!(self, Self::Pgs | Self::VobSub)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sidecar {
    pub path: PathBuf,
    pub language: Option<LangCode>,
    pub forced: bool,
    pub hearing_impaired: bool,
    pub format: Format,
}

/// How surely a file goes with the video, best first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    /// `Movie.en.srt` beside `Movie.mkv`.
    Beside,
    /// `Subs/Movie/2_English.srt`.
    NamedFolder,
    /// `Subs/Movie.en.srt`.
    SubsFolder,
    /// `Subs/English.srt`: no name, so probably for the only video there.
    Unnamed,
}

const FOLDERS: &[&str] = &["subs", "subtitles", "sub", "subtitle"];

/// The subtitle files for `video`, best match first: beside it before in a subfolder, then
/// ordinary before forced and SDH, then by name (numbers in order, so 2_ before 10_).
pub fn find(video: &Path) -> Vec<Sidecar> {
    let Some(stem) = video.file_stem().map(|s| s.to_string_lossy().into_owned()) else { return Vec::new() };
    let dir = match video.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let mut found: Vec<(Place, Sidecar)> = Vec::new();
    scan(&dir, Some(&stem), Place::Beside, &mut found);
    for sub in subdirs(&dir, |n| FOLDERS.iter().any(|f| n.eq_ignore_ascii_case(f))) {
        scan(&sub, Some(&stem), Place::SubsFolder, &mut found);
        scan(&sub, None, Place::Unnamed, &mut found);
        for named in subdirs(&sub, |n| n.eq_ignore_ascii_case(&stem)) {
            scan(&named, None, Place::NamedFolder, &mut found);
        }
    }
    found.sort_by(|(pa, a), (pb, b)| {
        pa.cmp(pb)
            .then(a.forced.cmp(&b.forced))
            .then(a.hearing_impaired.cmp(&b.hearing_impaired))
            .then_with(|| natural(&file_name(&a.path), &file_name(&b.path)))
    });
    found.dedup_by(|a, b| a.1.path == b.1.path);
    found.into_iter().map(|(_, s)| s).collect()
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default()
}

/// Compares names with any leading number compared as a number.
fn natural(a: &str, b: &str) -> Ordering {
    fn split(s: &str) -> (Option<u64>, &str) {
        let digits = s.bytes().take_while(u8::is_ascii_digit).count();
        (s[..digits].parse().ok(), &s[digits..])
    }
    let (na, ra) = split(a);
    let (nb, rb) = split(b);
    match (na, nb) {
        (Some(x), Some(y)) => x.cmp(&y).then_with(|| ra.cmp(rb)),
        _ => a.cmp(b),
    }
}

fn subdirs(dir: &Path, want: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut out: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()) && want(&e.file_name().to_string_lossy()))
        .map(|e| e.path())
        .collect();
    out.sort();
    out
}

/// Adds the subtitle files in `dir`. With a `stem`, only `stem.*.ext` (tags after the stem);
/// without one, any file, its whole name read as tags. For [`Place::Unnamed`], only files
/// whose name is nothing but tags ("2_English"), so other videos' subtitles are left out.
fn scan(dir: &Path, stem: Option<&str>, place: Place, out: &mut Vec<(Place, Sidecar)>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let names: Vec<String> = entries
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file() || t.is_symlink()))
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    let stem_lower = stem.map(str::to_lowercase);
    for name in &names {
        let Some((base, ext)) = name.rsplit_once('.') else { continue };
        let Some(format) = Format::from_extension(ext) else { continue };
        if format == Format::VobSub {
            // An .idx is only half of VobSub; its pictures are in the .sub of the same name.
            let sub = format!("{base}.sub").to_lowercase();
            if !names.iter().any(|n| n.to_lowercase() == sub) {
                continue;
            }
        }
        let tags = match &stem_lower {
            Some(stem) => {
                let lower = base.to_lowercase();
                if lower == *stem {
                    ""
                } else if lower.starts_with(stem.as_str()) && lower[stem.len()..].starts_with('.') {
                    // Byte offsets line up: lowercasing kept the stem's length (checked below).
                    match base.get(stem.len() + 1..) {
                        Some(t) if base.len() == lower.len() => t,
                        _ => continue,
                    }
                } else {
                    continue;
                }
            }
            None => base,
        };
        let parsed = parse_tags(tags);
        if place == Place::Unnamed && !(parsed.all_known && parsed.language.is_some()) {
            continue;
        }
        out.push((
            place,
            Sidecar {
                path: dir.join(name),
                language: parsed.language,
                forced: parsed.forced,
                hearing_impaired: parsed.hearing_impaired,
                format,
            },
        ));
    }
}

#[derive(Debug, Default, PartialEq)]
struct Tags {
    language: Option<LangCode>,
    forced: bool,
    hearing_impaired: bool,
    /// Every part was understood (a language, a flag or a number).
    all_known: bool,
}

/// Reads the tags in a subtitle's name after the video's: "en", "eng.forced",
/// "English.sdh", "pt-BR", "2_English", "pt_BR", "Portuguese (Brazil)".
fn parse_tags(s: &str) -> Tags {
    let mut t = Tags { all_known: true, ..Default::default() };
    let tokens: Vec<&str> = s
        .split(['.', '_', ' '])
        .map(|p| p.trim_matches(|c: char| "()[]{}".contains(c)))
        .filter(|p| !p.is_empty())
        .collect();
    let mut i = 0;
    while i < tokens.len() {
        let tok = tokens[i];
        let lower = tok.to_ascii_lowercase();
        i += 1;
        match lower.as_str() {
            "forced" | "foreign" => t.forced = true,
            "sdh" | "cc" | "hoh" => t.hearing_impaired = true,
            // "hi" after a language is "hearing impaired"; alone it's Hindi.
            "hi" if t.language.is_some() => t.hearing_impaired = true,
            "default" | "full" | "sub" | "subs" | "subtitles" => {}
            _ if lower.bytes().all(|b| b.is_ascii_digit()) => {}
            _ => match language::normalize(tok) {
                Some(mut lang) if t.language.is_none() => {
                    // "pt_BR" and "Portuguese (Brazil)" come apart into two tokens.
                    if lang.region.is_none()
                        && let Some(next) = tokens.get(i)
                        && let Some(region) = region_after(next)
                    {
                        lang.region = Some(region);
                        i += 1;
                    }
                    t.language = Some(lang);
                }
                Some(_) => {}
                None => t.all_known = false,
            },
        }
    }
    t
}

/// A token that's a region following a language: "BR" (in capitals, so "en.it" stays two
/// languages), "419", or a region or script we know by name or code ("Brazil", "Hans").
fn region_after(tok: &str) -> Option<String> {
    let looks_like_code = (tok.len() == 2 && tok.bytes().all(|b| b.is_ascii_uppercase()))
        || (tok.len() == 3 && tok.bytes().all(|b| b.is_ascii_digit()));
    if looks_like_code {
        return language::normalize(&format!("en-{tok}")).and_then(|l| l.region);
    }
    if language::normalize(tok).is_some() {
        return None;
    }
    language::known_region(tok).map(str::to_owned)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let p = std::env::temp_dir().join(format!("ss-subs-test-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Self(p)
        }

        fn touch(&self, rel: &str) {
            let p = self.0.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"").unwrap();
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn names(found: &[Sidecar], root: &Path) -> Vec<String> {
        found.iter().map(|s| s.path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/")).collect()
    }

    fn lang(s: &Sidecar) -> Option<String> {
        s.language.as_ref().map(|l| l.to_string())
    }

    #[test]
    fn tags() {
        let t = parse_tags("eng.forced");
        assert_eq!((t.language.unwrap().to_string(), t.forced, t.hearing_impaired), ("en".into(), true, false));
        let t = parse_tags("English.sdh");
        assert_eq!((t.language.unwrap().to_string(), t.forced, t.hearing_impaired), ("en".into(), false, true));
        assert_eq!(parse_tags("pt-BR").language.unwrap().to_string(), "pt-BR");
        assert_eq!(parse_tags("pt_BR").language.unwrap().to_string(), "pt-BR");
        assert_eq!(parse_tags("Portuguese (Brazil)").language.unwrap().to_string(), "pt-BR");
        assert_eq!(parse_tags("2_English").language.unwrap().to_string(), "en");
        assert_eq!(parse_tags("zh_Hans").language.unwrap().to_string(), "zh-Hans");
        assert!(parse_tags("2_English").all_known);
        let t = parse_tags("en.hi");
        assert_eq!((t.language.unwrap().to_string(), t.hearing_impaired), ("en".into(), true));
        assert_eq!(parse_tags("hi").language.unwrap().to_string(), "hi");
        assert_eq!(parse_tags("").language, None);
        let t = parse_tags("Director's Commentary");
        assert!(!t.all_known);
        assert_eq!(t.language, None);
    }

    #[test]
    fn beside_the_video() {
        let d = TempDir::new("beside");
        for f in [
            "Show S01E01.mkv",
            "Show S01E01.srt",
            "Show S01E01.en.srt",
            "show s01e01.ENG.Forced.SRT",
            "Show S01E01.English.sdh.srt",
            "Show S01E01.pt-BR.ass",
            "Show S01E01.de.sup",
            "Show S01E01.fr.idx",
            "Show S01E01.fr.sub",
            "Show S01E01.es.idx",
            "Show S01E01.nfo",
            "Show S01E02.en.srt",
            "Show S01E011.srt",
        ] {
            d.touch(f);
        }
        let found = find(&d.0.join("Show S01E01.mkv"));
        assert_eq!(
            names(&found, &d.0),
            [
                "Show S01E01.de.sup",
                "Show S01E01.en.srt",
                "Show S01E01.fr.idx",
                "Show S01E01.pt-BR.ass",
                "Show S01E01.srt",
                "Show S01E01.English.sdh.srt",
                "show s01e01.ENG.Forced.SRT",
            ]
        );
        let by = |n: &str| found.iter().find(|s| s.path.file_name().unwrap() == n).unwrap();
        assert_eq!(lang(by("Show S01E01.en.srt")).as_deref(), Some("en"));
        assert_eq!(lang(by("Show S01E01.srt")), None);
        assert_eq!(by("Show S01E01.pt-BR.ass").format, Format::Ass);
        assert_eq!(lang(by("Show S01E01.pt-BR.ass")).as_deref(), Some("pt-BR"));
        assert_eq!(by("Show S01E01.fr.idx").format, Format::VobSub);
        assert!(by("show s01e01.ENG.Forced.SRT").forced);
        assert!(by("Show S01E01.English.sdh.srt").hearing_impaired);
    }

    #[test]
    fn in_subs_folders() {
        let d = TempDir::new("folders");
        for f in [
            "Film.mp4",
            "Film.en.srt",
            "Subs/Film/2_English.srt",
            "Subs/Film/10_French.srt",
            "Subs/Film/3_English.srt",
            "Subs/Film/notes.txt",
            "SUBTITLES/Film.es.srt",
            "Subtitles/English.srt",
            "Subtitles/Other Film.en.srt",
        ] {
            d.touch(f);
        }
        let found = find(&d.0.join("Film.mp4"));
        let mut got = names(&found, &d.0);
        // Folder names differ only in case on Windows, where they're one folder.
        got.iter_mut().for_each(|n| *n = n.replace("SUBTITLES", "Subtitles"));
        let mut want = vec![
            "Film.en.srt",
            "Subs/Film/2_English.srt",
            "Subs/Film/3_English.srt",
            "Subs/Film/10_French.srt",
            "Subtitles/Film.es.srt",
            "Subtitles/English.srt",
        ];
        if cfg!(windows) {
            got.sort();
            want.sort();
        }
        assert_eq!(got, want);
        assert_eq!(lang(&found[3]).as_deref(), Some("fr"));
    }

    #[test]
    fn no_video_dir_no_panic() {
        assert!(find(Path::new("")).is_empty());
        assert!(find(Path::new("/nonexistent-ss-subs/video.mkv")).is_empty());
    }
}
