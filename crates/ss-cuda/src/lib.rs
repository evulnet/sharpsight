//! The NVIDIA driver's CUDA (nvcuda.dll, libcuda.so.1), loaded at run time, and what
//! Sharpsight does with it: memory, streams, timing events, and its own kernels (compiled
//! ahead of time to PTX, which the driver compiles for whichever GPU it's on).
//!
//! Everything runs in the device's *primary* context, the one NVIDIA's Video Effects SDK
//! (through its CUDA runtime) and FFmpeg's decoder are given too, so a frame's memory can
//! be passed between them without copying.

pub mod deint;
pub mod hdr;
pub mod interp;
mod ffi;
pub mod kernels;
mod memory;
pub mod deblur;
pub mod upscale;
pub mod oflow;
pub mod shrink;
pub mod skin;

use std::ffi::{CStr, c_int, c_void};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

pub use ffi::{CuStream, DevicePtr};
pub use memory::{Copy2d, DeviceBuffer, ImportedBuffer, Mem, PinnedBuffer};

/// The driver's CUDA, with the primary context of the device in use.
pub struct Cuda {
    pub(crate) fns: ffi::Fns,
    ctx: *mut c_void,
    device: c_int,
    /// The GPU's name, as the driver gives it ("NVIDIA GeForce RTX 5070 Ti").
    pub name: String,
    /// Its compute capability (12.0 for Blackwell GeForce).
    pub compute: (i32, i32),
    /// The driver's CUDA version, as 1000 * major + 10 * minor.
    pub driver_version: i32,
    _lib: libloading::Library,
}

// SAFETY: the driver API may be called from any thread; `ctx` is only handed to CUDA.
unsafe impl Send for Cuda {}
unsafe impl Sync for Cuda {}

impl Cuda {
    /// Whether the networks' kernels built for compute 8.0 (m16n8k16 products, `*_k16.ptx`)
    /// run here: on RTX 30 and newer, unless SHARPSIGHT_NO_K16 is set (to compare).
    pub fn k16(&self) -> bool {
        self.compute.0 >= 8 && std::env::var_os("SHARPSIGHT_NO_K16").is_none()
    }

    /// CUDA on the first GPU, loaded the first time. An error says why it can't be used
    /// (no NVIDIA driver, no GPU...).
    pub fn get() -> Result<&'static Cuda> {
        static CUDA: OnceLock<Result<Cuda, String>> = OnceLock::new();
        CUDA.get_or_init(|| Self::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load() -> Result<Self> {
        // For seeing what happens on a PC without one.
        if std::env::var_os("SHARPSIGHT_NO_CUDA").is_some() {
            bail!("CUDA turned off (SHARPSIGHT_NO_CUDA)");
        }
        let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        // SAFETY: the NVIDIA driver's CUDA library.
        let lib = unsafe { libloading::Library::new(name) }
            .with_context(|| format!("no NVIDIA driver ({name} isn't there)"))?;
        let fns = ffi::Fns::resolve(&lib)?;
        let mut cuda = Self {
            fns,
            ctx: std::ptr::null_mut(),
            device: 0,
            name: String::new(),
            compute: (0, 0),
            driver_version: 0,
            _lib: lib,
        };
        // SAFETY: plain calls with out-parameters.
        unsafe {
            cuda.check((cuda.fns.init)(0), "starting CUDA")?;
            let (mut device, mut ctx) = (0, std::ptr::null_mut());
            cuda.check((cuda.fns.device_get)(&mut device, 0), "finding a GPU")?;
            cuda.check((cuda.fns.primary_ctx_retain)(&mut ctx, device), "opening the GPU")?;
            (cuda.device, cuda.ctx) = (device, ctx);
            let mut buf = [0u8; 256];
            cuda.check((cuda.fns.device_get_name)(buf.as_mut_ptr().cast(), 256, cuda.device), "naming the GPU")?;
            cuda.name = CStr::from_bytes_until_nul(&buf).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let attr = |a| {
                let mut v = 0;
                if (cuda.fns.device_get_attribute)(&mut v, a, cuda.device) == 0 { v } else { 0 }
            };
            cuda.compute = (attr(ffi::ATTR_COMPUTE_MAJOR), attr(ffi::ATTR_COMPUTE_MINOR));
            let mut version = 0;
            let _ = (cuda.fns.driver_get_version)(&mut version);
            cuda.driver_version = version;
        }
        log::info!(
            "CUDA on {} (compute {}.{}, driver CUDA {}.{})",
            cuda.name,
            cuda.compute.0,
            cuda.compute.1,
            cuda.driver_version / 1000,
            cuda.driver_version % 1000 / 10
        );
        Ok(cuda)
    }

    /// Makes the context current on this thread: needed before the calls here, once per
    /// thread (it's cheap, so callers needn't track it).
    pub fn enter(&self) -> Result<()> {
        // SAFETY: our retained context.
        self.check(unsafe { (self.fns.ctx_set_current)(self.ctx) }, "using the GPU on this thread")
    }

    /// The context, for FFmpeg's decoder (a `CUcontext`).
    pub fn context(&self) -> *mut c_void {
        self.ctx
    }

    /// The GPU's UUID (as Vulkan's `deviceUUID` gives it), to find the same GPU there.
    pub fn uuid(&self) -> Result<[u8; 16]> {
        let mut uuid = [0; 16];
        // SAFETY: an out-parameter.
        self.check(unsafe { (self.fns.device_get_uuid)(&mut uuid, self.device) }, "identifying the GPU")?;
        Ok(uuid)
    }

    /// Free and total GPU memory, in bytes.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        self.enter()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: out-parameters.
        self.check(unsafe { (self.fns.mem_get_info)(&mut free, &mut total) }, "querying GPU memory")?;
        Ok((free, total))
    }

    /// Waits for all the GPU's work in this context.
    pub fn sync_all(&self) -> Result<()> {
        self.enter()?;
        // SAFETY: a plain call.
        self.check(unsafe { (self.fns.ctx_synchronize)() }, "waiting for the GPU")
    }

    /// Sets `len` bytes at `ptr` to `value`, and waits.
    ///
    /// # Safety
    /// `ptr` must be `len` bytes of GPU memory nothing else is using.
    pub unsafe fn memset(&self, ptr: DevicePtr, value: u8, len: usize) -> Result<()> {
        self.enter()?;
        // SAFETY: the caller vouches for the memory; the null stream, then a wait.
        self.check(
            unsafe { (self.fns.memset_d8_async)(ptr, value, len, std::ptr::null_mut()) },
            "clearing GPU memory",
        )?;
        self.sync_all()
    }

    pub(crate) fn check(&self, result: ffi::CuResult, what: &str) -> Result<()> {
        if result == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        // SAFETY: returns a static string, or leaves it null.
        unsafe { (self.fns.get_error_name)(result, &mut name) };
        let name = if name.is_null() {
            format!("CUDA error {result}")
        } else {
            // SAFETY: a NUL-terminated static string.
            unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
        };
        bail!("{what}: {name}")
    }
}

/// A queue of GPU work, run in order.
pub struct Stream {
    cuda: &'static Cuda,
    raw: CuStream,
}

// SAFETY: CUDA streams may be used from any thread, and from several at once.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new(cuda: &'static Cuda) -> Result<Self> {
        cuda.enter()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: an out-parameter. A blocking stream (it syncs with the legacy default
        // stream): NVIDIA's SDK does some of its work there, and expects it to.
        cuda.check(unsafe { (cuda.fns.stream_create)(&mut raw, 0) }, "creating a GPU stream")?;
        Ok(Self { cuda, raw })
    }

    pub fn cuda(&self) -> &'static Cuda {
        self.cuda
    }

    pub fn raw(&self) -> CuStream {
        self.raw
    }

    /// Waits for everything queued so far.
    pub fn sync(&self) -> Result<()> {
        self.cuda.enter()?;
        // SAFETY: our stream.
        self.cuda.check(unsafe { (self.cuda.fns.stream_synchronize)(self.raw) }, "waiting for the GPU")
    }

    /// Whether everything queued so far is done.
    pub fn done(&self) -> bool {
        // SAFETY: our stream.
        unsafe { (self.cuda.fns.stream_query)(self.raw) == 0 }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: ours; destroying it lets queued work finish first.
        unsafe {
            (self.cuda.fns.ctx_set_current)(self.cuda.ctx);
            (self.cuda.fns.stream_destroy)(self.raw);
        }
    }
}

/// A point in a stream's work, for timing it on the GPU's own clock.
pub struct Event {
    cuda: &'static Cuda,
    raw: *mut c_void,
}

// SAFETY: as for streams.
unsafe impl Send for Event {}

impl Event {
    pub fn new(cuda: &'static Cuda) -> Result<Self> {
        cuda.enter()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: an out-parameter.
        cuda.check(unsafe { (cuda.fns.event_create)(&mut raw, 0) }, "creating a GPU event")?;
        Ok(Self { cuda, raw })
    }

    /// Marks this point in `stream`'s work.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        // SAFETY: our event, a valid stream.
        self.cuda.check(unsafe { (self.cuda.fns.event_record)(self.raw, stream.raw) }, "recording a GPU event")
    }

    /// Whether the GPU has got this far.
    pub fn done(&self) -> bool {
        // SAFETY: our event.
        unsafe { (self.cuda.fns.event_query)(self.raw) == 0 }
    }

    pub fn sync(&self) -> Result<()> {
        // SAFETY: our event.
        self.cuda.check(unsafe { (self.cuda.fns.event_synchronize)(self.raw) }, "waiting for the GPU")
    }

    /// Milliseconds of GPU time from `start` to this, once both are done.
    pub fn since(&self, start: &Event) -> Option<f32> {
        let mut ms = 0.0;
        // SAFETY: two of our events.
        (unsafe { (self.cuda.fns.event_elapsed_time)(&mut ms, start.raw, self.raw) } == 0).then_some(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: ours.
        unsafe { (self.cuda.fns.event_destroy)(self.raw) };
    }
}
