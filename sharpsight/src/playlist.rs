//! The playlist: videos in an order of the user's, played one after another or one at a
//! time, kept between runs, and loaded from and saved to .m3u8 (and .m3u) files.

use std::path::{Path, PathBuf};

use anyhow::Context;

/// Extensions taken as video when a folder's added.
pub const VIDEOS: &[&str] = &[
    "3g2", "3gp", "asf", "avi", "divx", "flv", "m2t", "m2ts", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "mts", "ogm",
    "ogv", "rm", "rmvb", "ts", "vob", "webm", "wmv", "y4m",
];

fn has_extension(path: &Path, of: &[&str]) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| of.iter().any(|v| v.eq_ignore_ascii_case(e)))
}

pub fn is_playlist(path: &Path) -> bool {
    has_extension(path, &["m3u", "m3u8"])
}

/// The entries of a playlist file, relative ones from its folder. Lines starting `#`
/// (`#EXTM3U`, `#EXTINF`) are skipped, as are web addresses; `file://` ones are taken.
/// The text's UTF-8 (.m3u8), or for old .m3u files, Windows-1252.
pub fn read(path: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let text = sharpsight_subs::text::to_utf8(&bytes);
    let base = path.parent().unwrap_or(Path::new("."));
    Ok(text.lines().filter_map(|l| entry(l.trim(), base)).collect())
}

fn entry(line: &str, base: &Path) -> Option<PathBuf> {
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    if let Some(rest) = line.strip_prefix("file://") {
        // file:///C:/a%20b.mkv or file:///home/a.mkv
        let rest = rest.strip_prefix("localhost").unwrap_or(rest);
        let decoded = percent_decode(rest);
        let windows = decoded.len() > 2 && decoded.as_bytes()[0] == b'/' && decoded.as_bytes()[2] == b':';
        return Some(PathBuf::from(if windows { &decoded[1..] } else { &decoded[..] }));
    }
    if line.contains("://") {
        return None;
    }
    Some(base.join(line))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2]))
        {
            out.push((h * 16 + l) as u8);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Saves `entries` as an extended M3U playlist in UTF-8, with full paths (so it can be
/// moved), each with its name as its title.
pub fn write(path: &Path, entries: &[PathBuf]) -> anyhow::Result<()> {
    let mut text = String::from("#EXTM3U\n");
    for e in entries {
        let full = std::path::absolute(e).unwrap_or_else(|_| e.clone());
        let title = e.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        text.push_str(&format!("#EXTINF:-1,{title}\n{}\n", full.display()));
    }
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

/// What adding `paths` adds: videos as they are, folders as the videos in them (by
/// name, "2" before "10"), and playlists as their entries.
pub fn expand(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut videos: Vec<PathBuf> = std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && has_extension(p, VIDEOS))
                .collect();
            videos.sort_by(|a, b| natural(&a.to_string_lossy(), &b.to_string_lossy()));
            out.extend(videos);
        } else if is_playlist(p) {
            match read(p) {
                Ok(entries) => out.extend(entries),
                Err(e) => log::warn!("{e:#}"),
            }
        } else {
            out.push(p.clone());
        }
    }
    out
}

/// Text order, case aside, with runs of digits compared as numbers.
fn natural(a: &str, b: &str) -> std::cmp::Ordering {
    let (mut a, mut b) = (a.chars().peekable(), b.chars().peekable());
    loop {
        match (a.peek().copied(), b.peek().copied()) {
            (None, None) => return std::cmp::Ordering::Equal,
            (None, _) => return std::cmp::Ordering::Less,
            (_, None) => return std::cmp::Ordering::Greater,
            (Some(x), Some(y)) if x.is_ascii_digit() && y.is_ascii_digit() => {
                let num = |it: &mut std::iter::Peekable<std::str::Chars>| {
                    let mut s = String::new();
                    while let Some(c) = it.peek().copied().filter(char::is_ascii_digit) {
                        s.push(c);
                        it.next();
                    }
                    s
                };
                let (x, y) = (num(&mut a), num(&mut b));
                let (tx, ty) = (x.trim_start_matches('0'), y.trim_start_matches('0'));
                let o = tx.len().cmp(&ty.len()).then_with(|| tx.cmp(ty));
                if o.is_ne() {
                    return o;
                }
            }
            (Some(x), Some(y)) => {
                let o = x.to_lowercase().cmp(y.to_lowercase());
                if o.is_ne() {
                    return o;
                }
                a.next();
                b.next();
            }
        }
    }
}

/// Where playing the whole list is up to, kept right as entries are moved and removed:
/// the entry playing (if it's still there), and the one to play after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    pub current: Option<usize>,
    pub next: usize,
}

impl Cursor {
    pub fn at(i: usize) -> Self {
        Self { current: Some(i), next: i + 1 }
    }

    pub fn removed(&mut self, i: usize) {
        match self.current {
            Some(c) if c == i => self.current = None,
            Some(c) if c > i => self.current = Some(c - 1),
            _ => {}
        }
        if i < self.next {
            self.next -= 1;
        }
    }

    /// Entry `from` taken out and put back at `to` (an index of the list without it).
    pub fn moved(&mut self, from: usize, to: usize) {
        let was = self.current == Some(from);
        self.removed(from);
        if was {
            *self = Self::at(to);
        } else {
            if let Some(c) = self.current
                && c >= to
            {
                self.current = Some(c + 1);
            }
            if to < self.next {
                self.next += 1;
            }
        }
    }
}

/// Moves `list[from]` to before what's at `to` (as the list is now; `list.len()` for the end).
/// Returns where it ended up.
pub fn move_entry<T>(list: &mut Vec<T>, from: usize, to: usize) -> usize {
    let item = list.remove(from);
    let to = if to > from { to - 1 } else { to }.min(list.len());
    list.insert(to, item);
    to
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playlists_are_read() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/test-playlist");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.m3u8");
        std::fs::write(
            &p,
            "\u{feff}#EXTM3U\n#EXTINF:-1,One\none.mkv\n\n  sub/two.mp4  \nhttps://example.com/x.mp4\nfile:///tmp/a%20b.mkv\n",
        )
        .unwrap();
        let got = read(&p).unwrap();
        assert_eq!(got, [dir.join("one.mkv"), dir.join("sub/two.mp4"), PathBuf::from("/tmp/a b.mkv")]);
        // Saved (with full paths, as the system writes them: "/tmp" is C:\tmp on Windows)
        // and read back, the same.
        let q = dir.join("b.m3u8");
        write(&q, &got).unwrap();
        let full: Vec<_> = got.iter().map(|p| std::path::absolute(p).unwrap()).collect();
        assert_eq!(read(&q).unwrap(), full);
        // Old .m3u in Windows-1252.
        std::fs::write(dir.join("c.m3u"), b"caf\xe9.mkv\n").unwrap();
        assert_eq!(read(&dir.join("c.m3u")).unwrap(), [dir.join("café.mkv")]);
        assert_eq!(entry("file:///C:/v/a%20b.mkv", Path::new(".")), Some(PathBuf::from("C:/v/a b.mkv")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn names_sort_naturally() {
        let mut v = vec!["clip 10", "Clip 2", "clip 1", "b"];
        v.sort_by(|a, b| natural(a, b));
        assert_eq!(v, ["b", "clip 1", "Clip 2", "clip 10"]);
    }

    #[test]
    fn the_cursor_follows_the_list() {
        // a b [c] d e: playing c, d next.
        let mut c = Cursor::at(2);
        c.removed(0); // b [c] d e
        assert_eq!(c, Cursor { current: Some(1), next: 2 });
        c.removed(1); // b d e: c gone, d still next.
        assert_eq!(c, Cursor { current: None, next: 1 });
        let mut c = Cursor::at(2);
        // a b [c] d e: c moved to the front, then what was after it at the front plays next.
        let mut list = vec!['a', 'b', 'c', 'd', 'e'];
        let to = move_entry(&mut list, 2, 0);
        c.moved(2, to);
        assert_eq!((list.clone(), c), (vec!['c', 'a', 'b', 'd', 'e'], Cursor::at(0)));
        // e moved to just after c: it's next.
        let to = move_entry(&mut list, 4, 1);
        c.moved(4, to);
        assert_eq!(list, ['c', 'e', 'a', 'b', 'd']);
        assert_eq!(c, Cursor { current: Some(0), next: 1 });
        // a moved to the end: c's still playing, e still next.
        let to = move_entry(&mut list, 2, 5);
        c.moved(2, to);
        assert_eq!(list, ['c', 'e', 'b', 'd', 'a']);
        assert_eq!(c, Cursor { current: Some(0), next: 1 });
    }
}
