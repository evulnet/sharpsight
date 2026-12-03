//! Builds the C shim (shim/shim.c) against FFmpeg's headers, and links FFmpeg's libraries
//! (avformat, avcodec, avutil, swresample, swscale) dynamically.
//!
//! Where FFmpeg is found, first match wins:
//! - `SHARPSIGHT_FFMPEG_INCLUDE` and `SHARPSIGHT_FFMPEG_LIB`: the folders themselves;
//! - `SHARPSIGHT_FFMPEG_DIR`: a prefix with `include/` and `lib/` (as in BtbN's Windows
//!   builds), or with a multiarch folder under them (`include/x86_64-linux-gnu/`, as in
//!   Debian's and Ubuntu's -dev packages);
//! - pkg-config (libavformat and the rest).

use std::env;
use std::path::{Path, PathBuf};

const LIBS: [&str; 5] = ["avformat", "avcodec", "swscale", "swresample", "avutil"];

fn main() {
    for var in ["SHARPSIGHT_FFMPEG_DIR", "SHARPSIGHT_FFMPEG_INCLUDE", "SHARPSIGHT_FFMPEG_LIB"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=shim/shim.c");
    println!("cargo:rerun-if-changed=shim/shim.h");

    let includes = match (env::var_os("SHARPSIGHT_FFMPEG_INCLUDE"), env::var_os("SHARPSIGHT_FFMPEG_LIB")) {
        (Some(inc), Some(lib)) => {
            link(&PathBuf::from(lib));
            vec![PathBuf::from(inc)]
        }
        _ => match env::var_os("SHARPSIGHT_FFMPEG_DIR") {
            Some(dir) => {
                let dir = PathBuf::from(dir);
                let inc = find(&dir.join("include"), |d| d.join("libavcodec/avcodec.h").is_file())
                    .unwrap_or_else(|| panic!("no libavcodec/avcodec.h under {}", dir.join("include").display()));
                let lib = ["lib", "lib64"]
                    .iter()
                    .find_map(|l| find(&dir.join(l), has_avcodec))
                    .unwrap_or_else(|| panic!("no avcodec library under {}", dir.join("lib").display()));
                link(&lib);
                vec![inc]
            }
            None => pkg_config(),
        },
    };

    let mut build = cc::Build::new();
    build.file("shim/shim.c").includes(&includes).warnings(true);
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        // C11 for FFmpeg's headers (inline, designated initialisers); 4996: "deprecated" CRT names.
        build.flag("/std:c11").flag("/wd4996");
    } else {
        build.flag("-std=c11");
    }
    build.compile("ssm_shim");
}

/// `dir` if `test` holds for it, else the first folder in it for which it does.
fn find(dir: &Path, test: impl Fn(&Path) -> bool) -> Option<PathBuf> {
    if test(dir) {
        return Some(dir.to_path_buf());
    }
    let mut subs: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.filter_map(|e| Some(e.ok()?.path())).collect();
    subs.sort();
    subs.into_iter().find(|d| d.is_dir() && test(d))
}

fn has_avcodec(dir: &Path) -> bool {
    ["libavcodec.so", "avcodec.lib", "libavcodec.dll.a", "libavcodec.dylib", "libavcodec.a"]
        .iter()
        .any(|f| dir.join(f).exists())
}

fn link(lib: &Path) {
    println!("cargo:rustc-link-search=native={}", lib.display());
    for l in LIBS {
        println!("cargo:rustc-link-lib=dylib={l}");
    }
}

fn pkg_config() -> Vec<PathBuf> {
    let mut includes = Vec::new();
    for l in LIBS {
        let lib = pkg_config::Config::new().probe(&format!("lib{l}")).unwrap_or_else(|e| {
            panic!(
                "FFmpeg's lib{l} wasn't found by pkg-config ({e}); \
                 set SHARPSIGHT_FFMPEG_DIR to an FFmpeg with include/ and lib/"
            )
        });
        includes.extend(lib.include_paths);
    }
    includes.dedup();
    includes
}
