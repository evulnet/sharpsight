//! NVIDIA's Video Effects SDK: RTX Video Super Resolution (with its denoise and deblur
//! modes) and RTX HDR (TrueHDR), on frames in CUDA memory.
//!
//! The SDK isn't shipped with Sharpsight: [`setup`] downloads NVIDIA's own package (the
//! `nvidia-vfx` wheel on pypi.nvidia.com) and keeps its libraries in [`setup::dir`], and
//! [`Sdk::get`] loads them from there at run time. Nothing here is needed to build or start.

mod effect;
pub mod ffi;
mod image;
pub mod setup;

use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};
pub use sharpsight_cuda::{Cuda, Stream};

pub use effect::{Effect, FrameGen, FrameGenQuality, Level, Mode, SuperRes, TrueHdr, TrueHdrTuning};
pub use image::{Colour, Image, Matrix, Pixels};

/// The SDK, loaded.
pub struct Sdk {
    pub fns: ffi::Fns,
    /// CUDA, whose primary context the SDK's CUDA runtime uses too.
    pub cuda: &'static Cuda,
    /// The SDK's version, as major.minor.patch.build.
    pub version: [u8; 4],
    _libs: Vec<libloading::Library>,
}

// SAFETY: the SDK's entry points may be called from any thread.
unsafe impl Send for Sdk {}
unsafe impl Sync for Sdk {}

impl Sdk {
    /// The SDK from [`setup::dir`], loaded the first time it can be. An error says why it
    /// can't be used (not set up, no NVIDIA GPU, an old driver...); asking again tries again
    /// (after setup, say).
    pub fn get() -> Result<&'static Sdk> {
        static SDK: OnceLock<Sdk> = OnceLock::new();
        static LOADING: std::sync::Mutex<()> = std::sync::Mutex::new(());
        if let Some(s) = SDK.get() {
            return Ok(s);
        }
        let _one_at_a_time = LOADING.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = SDK.get() {
            return Ok(s);
        }
        let sdk = Self::load(&setup::dir())?;
        Ok(SDK.get_or_init(|| sdk))
    }

    fn load(dir: &Path) -> Result<Self> {
        if !setup::is_installed(dir) {
            bail!("NVIDIA's Video Effects SDK isn't set up (run `sharpsight setup`)");
        }
        let cuda = Cuda::get()?;
        cuda.enter()?;
        let libs = load_libraries(dir)?;
        let fns = resolve(&libs)?;
        let mut v = 0;
        // SAFETY: an out-parameter.
        check(&fns, unsafe { (fns.get_version)(&mut v) }, "getting the SDK's version")?;
        let version = v.to_be_bytes();
        log::info!("NVIDIA Video Effects SDK {}.{}.{}.{}", version[0], version[1], version[2], version[3]);
        Ok(Self { fns, cuda, version, _libs: libs })
    }

    /// Makes the SDK's CUDA context current on this thread.
    pub fn enter(&self) -> Result<()> {
        self.cuda.enter()
    }

    /// The SDK's message for a status code.
    pub fn error(&self, status: ffi::Status) -> String {
        // SAFETY: returns a static string (or null).
        let s = unsafe { (self.fns.error_string)(status) };
        if s.is_null() {
            format!("error {status}")
        } else {
            // SAFETY: a NUL-terminated static string.
            format!("{} ({status})", unsafe { CStr::from_ptr(s) }.to_string_lossy())
        }
    }
}

pub(crate) fn check(fns_or_sdk: &ffi::Fns, status: ffi::Status, what: &str) -> Result<()> {
    if status == ffi::SUCCESS {
        return Ok(());
    }
    // SAFETY: returns a static string (or null).
    let s = unsafe { (fns_or_sdk.error_string)(status) };
    let msg = if s.is_null() {
        format!("error {status}")
    } else {
        // SAFETY: a NUL-terminated static string.
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    };
    bail!("{what}: {msg} ({status})")
}

/// The order the SDK's libraries have to be loaded in, dependencies first (as NVIDIA's
/// own loader does): CUDA runtime, NPP, cuDNN, the SDK's core, then the effects.
fn load_order(names: &mut [String]) {
    fn rank(name: &str) -> u8 {
        let n = name.to_ascii_lowercase();
        let n = n.strip_prefix("lib").unwrap_or(&n);
        match () {
            _ if n.starts_with("crypto") => 0,
            _ if ["cudart", "cublas", "cufft", "curand"].iter().any(|p| n.starts_with(p)) => 1,
            _ if n.starts_with("npp") => 2,
            _ if n.starts_with("cudnn") => 3,
            _ if n.starts_with("nvcvimage") => 4,
            _ if n.starts_with("nvngxruntime") => 5,
            _ if n.starts_with("videofxlocal") => 6,
            _ if n.starts_with("nvvideoeffects") || n.starts_with("videofx") => 7,
            _ if n.starts_with("nvvfx") || n.starts_with("nvngx_") || n.starts_with("nvidia-ngx") => 8,
            _ => 9,
        }
    }
    names.sort_by(|a, b| rank(a).cmp(&rank(b)).then_with(|| a.cmp(b)));
}

fn library_names(dir: &Path) -> Result<Vec<String>> {
    let suffix = if cfg!(windows) { ".dll" } else { ".so" };
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(suffix) || (!cfg!(windows) && n.contains(".so.")))
        .collect();
    load_order(&mut names);
    Ok(names)
}

fn load_libraries(dir: &Path) -> Result<Vec<libloading::Library>> {
    let mut libs = Vec::new();
    #[cfg(windows)]
    set_dll_directory(dir);
    for name in library_names(dir)? {
        let path = dir.join(&name);
        match open(&path) {
            Ok(lib) => libs.push(lib),
            // NVIDIA's loader carries on too: some are needed only by effects not used.
            Err(e) => log::debug!("couldn't load {name}: {e}"),
        }
    }
    Ok(libs)
}

#[cfg(windows)]
fn open(path: &Path) -> std::result::Result<libloading::Library, libloading::Error> {
    use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library};
    // SAFETY: NVIDIA's libraries, whose initialisers are safe to run.
    unsafe { Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH).map(Into::into) }
}

#[cfg(unix)]
fn open(path: &Path) -> std::result::Result<libloading::Library, libloading::Error> {
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    // SAFETY: NVIDIA's libraries, whose initialisers are safe to run. Global, so the ones
    // loaded later (and the effects the SDK opens itself) find their symbols.
    unsafe { Library::open(Some(path), RTLD_NOW | RTLD_GLOBAL).map(Into::into) }
}

/// So the libraries the SDK opens by name later (its effects) are found in `dir`.
#[cfg(windows)]
fn set_dll_directory(dir: &Path) {
    use std::os::windows::ffi::OsStrExt;
    unsafe extern "system" {
        fn SetDllDirectoryW(path: *const u16) -> i32;
    }
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: a NUL-terminated path.
    if unsafe { SetDllDirectoryW(wide.as_ptr()) } == 0 {
        log::debug!("SetDllDirectory failed");
    }
}

fn resolve(libs: &[libloading::Library]) -> Result<ffi::Fns> {
    fn find<T: Copy>(libs: &[libloading::Library], name: &str) -> Result<T> {
        let symbol = format!("{name}\0");
        for lib in libs {
            // SAFETY: the type is the one the SDK's headers declare for `name`.
            if let Ok(s) = unsafe { lib.get::<T>(symbol.as_bytes()) } {
                return Ok(*s);
            }
        }
        bail!("the SDK has no {name} (is it a different version?)")
    }
    Ok(ffi::Fns {
        get_version: find(libs, "NvVFX_GetVersion")?,
        create_effect: find(libs, "NvVFX_CreateEffect")?,
        destroy_effect: find(libs, "NvVFX_DestroyEffect")?,
        set_u32: find(libs, "NvVFX_SetU32")?,
        set_f32: find(libs, "NvVFX_SetF32")?,
        set_image: find(libs, "NvVFX_SetImage")?,
        set_cuda_stream: find(libs, "NvVFX_SetCudaStream")?,
        get_string: find(libs, "NvVFX_GetString")?,
        load: find(libs, "NvVFX_Load")?,
        run: find(libs, "NvVFX_Run")?,
        image_init: find(libs, "NvCVImage_Init")?,
        image_alloc: find(libs, "NvCVImage_Alloc")?,
        image_dealloc: find(libs, "NvCVImage_Dealloc")?,
        image_transfer: find(libs, "NvCVImage_Transfer")?,
        error_string: find(libs, "NvCV_GetErrorStringFromCode")?,
    })
}

/// Where Sharpsight keeps what it downloads.
pub fn data_dir() -> PathBuf {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")));
    base.unwrap_or_else(std::env::temp_dir).join(if cfg!(windows) { "Sharpsight" } else { "sharpsight" })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_dependencies_first() {
        let mut names: Vec<String> = [
            "nvVFXVideoSuperRes.dll",
            "NVVideoEffects.dll",
            "nppc64_12.dll",
            "nvngx_vsr.dll",
            "cudart64_12.dll",
            "NVCVImage.dll",
            "nvngxruntime.dll",
        ]
        .map(String::from)
        .into();
        load_order(&mut names);
        assert_eq!(
            names,
            [
                "cudart64_12.dll",
                "nppc64_12.dll",
                "NVCVImage.dll",
                "nvngxruntime.dll",
                "NVVideoEffects.dll",
                "nvVFXVideoSuperRes.dll",
                "nvngx_vsr.dll"
            ]
        );
    }
}
