//! Getting the SDK: NVIDIA publishes its libraries as a Python wheel (`nvidia-vfx`, on
//! pypi.nvidia.com). It's downloaded from NVIDIA, checked against the checksum pinned
//! here, and only its libraries (`nvvfx/libs/`) are kept. Python isn't needed.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};

pub const VERSION: &str = "0.2.0.0";

struct Wheel {
    file: &'static str,
    sha256: &'static str,
}

#[cfg(all(windows, target_arch = "x86_64"))]
const WHEEL: Option<Wheel> = Some(Wheel {
    file: "nvidia_vfx-0.2.0.0-cp312-abi3-win_amd64.whl",
    sha256: "cebaa12411f7e22b39293205c5c4d07b8073d14ca1e0e7727ee4375207a36445",
});

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const WHEEL: Option<Wheel> = Some(Wheel {
    file: "nvidia_vfx-0.2.0.0-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
    sha256: "0252866a7b798a6f92c8543443d88f716e8c5bbc6a7ddd77a2754728dada9fa8",
});

#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", target_arch = "x86_64"))))]
const WHEEL: Option<Wheel> = None;

const INDEX: &str = "https://pypi.nvidia.com/nvidia-vfx";

/// Where the SDK's libraries are kept.
pub fn dir() -> PathBuf {
    crate::data_dir().join(format!("nvidia-vfx-{VERSION}"))
}

/// Written last, once every library is in place.
const DONE: &str = "installed";

pub fn is_installed(dir: &Path) -> bool {
    dir.join(DONE).is_file()
}

/// Where NVIDIA's package for this system is, and its SHA-256 (for an installer that
/// downloads it itself, then hands it to [`install`]).
pub fn wheel() -> Option<(String, &'static str)> {
    WHEEL.map(|w| (format!("{INDEX}/{}", w.file), w.sha256))
}

/// Downloads and unpacks the SDK into [`dir`], unless it's there. `from` is NVIDIA's
/// package already downloaded (checked all the same, and left where it is). `status`
/// hears how it's going (a line at a time).
pub fn install(from: Option<&Path>, status: &dyn Fn(&str)) -> Result<PathBuf> {
    let dir = dir();
    if is_installed(&dir) {
        return Ok(dir);
    }
    let Some(wheel) = WHEEL else { bail!("NVIDIA's Video Effects SDK isn't available for this system") };
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let part = dir.join("download.part");
    let package = match from {
        Some(p) => p,
        None => {
            status("Downloading NVIDIA's Video Effects SDK (about 440 MB)…");
            download(&format!("{INDEX}/{}", wheel.file), &part)?;
            &part
        }
    };
    status("Checking it…");
    let got = sha256_file(package).with_context(|| format!("reading {}", package.display()))?;
    if got != wheel.sha256 {
        let _ = std::fs::remove_file(&part);
        bail!("NVIDIA's Video Effects SDK didn't download correctly (its checksum is wrong); try again");
    }
    status("Unpacking it…");
    let n = unpack_libs(package, &dir)?;
    let _ = std::fs::remove_file(&part);
    if n == 0 {
        bail!("NVIDIA's package had no libraries in it");
    }
    std::fs::write(dir.join(DONE), format!("nvidia-vfx {VERSION}\n"))?;
    status("NVIDIA's Video Effects SDK is set up.");
    Ok(dir)
}

fn download(url: &str, to: &Path) -> Result<()> {
    let mut tries = 0;
    loop {
        let mut c = Command::new("curl");
        sharpsight_no_console(&mut c);
        let out = c
            .args(["-fsSL", "--retry", "2", "--connect-timeout", "20", "-o"])
            .arg(to)
            .arg(url)
            .stdin(Stdio::null())
            .output()
            .context("running curl")?;
        tries += 1;
        if out.status.success() {
            return Ok(());
        }
        let err = String::from_utf8_lossy(&out.stderr).trim().to_owned();
        if tries == 3 {
            let _ = std::fs::remove_file(to);
            bail!("couldn't download {url}: {err}");
        }
        log::debug!("curl failed ({err}), trying again");
        std::thread::sleep(Duration::from_secs(2 * tries));
    }
}

fn sharpsight_no_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let _ = cmd;
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = hmac_sha256::Hash::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Unpacks the wheel's `nvvfx/libs/*` into `dir` (flat), each through a temporary file.
/// Returns how many there were.
fn unpack_libs(wheel: &Path, dir: &Path) -> Result<usize> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(wheel)?).context("reading NVIDIA's package")?;
    let mut n = 0;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let Some(name) = entry.name().strip_prefix("nvvfx/libs/").map(str::to_owned) else { continue };
        if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
            continue;
        }
        let dest = dir.join(&name);
        let tmp = dir.join(format!("{name}.part"));
        let mut out = std::fs::File::create(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
        std::io::copy(&mut entry, &mut out)?;
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, &dest).with_context(|| format!("writing {}", dest.display()))?;
        n += 1;
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_only_the_libraries() {
        let dir = std::env::temp_dir().join(format!("sharpsight-vfx-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wheel = dir.join("w.whl");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&wheel).unwrap());
            let o = zip::write::SimpleFileOptions::default();
            for (name, data) in [
                ("nvvfx/libs/a.dll", "A"),
                ("nvvfx/libs/b.so.1", "B"),
                ("nvvfx/effects/base.py", "x"),
                ("nvvfx/libs/../evil.dll", "x"),
            ] {
                z.start_file(name, o).unwrap();
                z.write_all(data.as_bytes()).unwrap();
            }
            z.finish().unwrap();
        }
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        assert_eq!(unpack_libs(&wheel, &out).unwrap(), 2);
        assert_eq!(std::fs::read_to_string(out.join("a.dll")).unwrap(), "A");
        assert_eq!(std::fs::read_to_string(out.join("b.so.1")).unwrap(), "B");
        assert!(!dir.join("evil.dll").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
