//! Asks GitHub whether there's a newer release, at most once a day, unless turned off.
//! Nothing's sent but the request itself, as "Sharpsight/<version>".

use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

/// A release newer than this one.
#[derive(Debug, Clone, PartialEq)]
pub struct Newer {
    /// "0.2.0".
    pub version: String,
    /// Its page, to download it from.
    pub url: String,
}

/// The repository's releases (from Cargo.toml).
pub fn releases_page() -> String {
    format!("{}/releases", env!("CARGO_PKG_REPOSITORY"))
}

/// The latest release, if it's newer than this build.
pub fn check() -> Result<Option<Newer>> {
    let repo = env!("CARGO_PKG_REPOSITORY").trim_start_matches("https://github.com/");
    let api = format!("https://api.github.com/repos/{repo}/releases/latest");
    let mut c = Command::new("curl");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = c
        .args(["-fsSL", "--max-time", "20", "-H", "Accept: application/vnd.github+json", "-A"])
        .arg(format!("Sharpsight/{}", env!("CARGO_PKG_VERSION")))
        .arg(&api)
        .stdin(Stdio::null())
        .output()
        .context("running curl")?;
    if !out.status.success() {
        bail!("{}", String::from_utf8_lossy(&out.stderr).trim());
    }
    let body = String::from_utf8_lossy(&out.stdout);
    let tag = json_string(&body, "tag_name").context("no tag in GitHub's answer")?;
    let url = json_string(&body, "html_url").unwrap_or_else(releases_page);
    let version = tag.trim_start_matches('v').to_string();
    // Not every release has a Mac app: on a Mac, only one that does.
    if cfg!(target_os = "macos") && !body.contains("-macos-arm64.zip\"") {
        return Ok(None);
    }
    Ok(is_newer(&version, env!("CARGO_PKG_VERSION")).then_some(Newer { version, url }))
}

/// A top-level string field of a JSON object (the first one by that name: GitHub puts the
/// release's own fields before its assets').
fn json_string(json: &str, field: &str) -> Option<String> {
    let at = json.find(&format!("\"{field}\""))? + field.len() + 2;
    let rest = json[at..].trim_start().strip_prefix(':')?.trim_start().strip_prefix('"')?;
    let mut s = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(s),
            '\\' => match chars.next()? {
                'n' => s.push('\n'),
                't' => s.push('\t'),
                'u' => {
                    let hex: String = chars.by_ref().take(4).collect();
                    s.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
                }
                c => s.push(c),
            },
            c => s.push(c),
        }
    }
    None
}

/// `a` is a later version than `b` ("0.10.0" after "0.9.1"; a pre-release before its
/// release: "1.0.0-rc1" before "1.0.0").
fn is_newer(a: &str, b: &str) -> bool {
    fn parts(v: &str) -> (Vec<u64>, bool) {
        let (main, pre) = v.split_once('-').map_or((v, false), |(m, _)| (m, true));
        (main.split('.').map(|p| p.parse().unwrap_or(0)).collect(), pre)
    }
    let ((mut x, xpre), (mut y, ypre)) = (parts(a), parts(b));
    let n = x.len().max(y.len());
    x.resize(n, 0);
    y.resize(n, 0);
    match x.cmp(&y) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => !xpre && ypre,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(is_newer("0.2.0", "0.1.0"));
        assert!(is_newer("0.10.0", "0.9.1"));
        assert!(is_newer("1.0", "0.9.9"));
        assert!(!is_newer("0.1.0", "0.1.0"));
        assert!(!is_newer("0.1.0", "0.2.0"));
        assert!(is_newer("1.0.0", "1.0.0-rc1"));
        assert!(!is_newer("1.0.0-rc1", "1.0.0"));
    }

    #[test]
    fn reads_githubs_answer() {
        let body = r#"{"url":"x","html_url":"https://github.com/o/r/releases/tag/v0.2.0","id":1,
            "tag_name" : "v0.2.0","name":"Sharpsight \"0.2\"","assets":[{"html_url":"no"}]}"#;
        assert_eq!(json_string(body, "tag_name").as_deref(), Some("v0.2.0"));
        assert_eq!(json_string(body, "html_url").as_deref(), Some("https://github.com/o/r/releases/tag/v0.2.0"));
        assert_eq!(json_string(body, "name").as_deref(), Some("Sharpsight \"0.2\""));
        assert_eq!(json_string(body, "missing"), None);
    }
}
