//! The GPU's optical flow hardware (NVOFA, on RTX 20 and newer), through the library the
//! driver installs (nvofapi64.dll, libnvidia-opticalflow.so.1), loaded at run time: motion
//! vectors between two 8-bit grey pictures in CUDA memory, and how well each matched.
//!
//! The declarations follow NVIDIA's Optical Flow SDK interface headers, version 2.0
//! (nvOpticalFlowCommon.h and nvOpticalFlowCuda.h, BSD-3-Clause, at
//! github.com/NVIDIA/NVIDIAOpticalFlowSDK). Nothing of the SDK is shipped.
//!
//! A flow vector is where a block of the *input* picture is found in the *reference* one,
//! in pixels (S10.5 fixed point: divide by 32), one for each grid cell (1, 2 or 4 pixels
//! square; Turing has only 4). The cost is how badly it matched (0 to 255, lower better).

use std::ffi::{c_char, c_void};
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

use crate::{CuStream, Cuda, DevicePtr, Stream};

// ---- The interface, as the headers declare it (natural C layout, no packing). ----

type Status = u32;
type Handle = *mut c_void;
type BufferHandle = *mut c_void;

// 2.0, as major << 4 | minor.
const API_VERSION: u32 = 2 << 4;
const SUCCESS: Status = 0;
const TRUE: u32 = 1;
const FALSE: u32 = 0;

// NV_OF_CAPS
const CAPS_OUTPUT_GRID_SIZES: u32 = 0;
const CAPS_WIDTH_MIN: u32 = 4;
const CAPS_HEIGHT_MIN: u32 = 5;
const CAPS_WIDTH_MAX: u32 = 6;
const CAPS_HEIGHT_MAX: u32 = 7;
// NV_OF_MODE_OPTICALFLOW
const MODE_OPTICAL_FLOW: u32 = 1;
// NV_OF_BUFFER_USAGE
const USAGE_INPUT: u32 = 1;
const USAGE_OUTPUT: u32 = 2;
const USAGE_COST: u32 = 4;
// NV_OF_BUFFER_FORMAT
const FORMAT_GRAYSCALE8: u32 = 1;
const FORMAT_SHORT2: u32 = 5;
const FORMAT_UINT8: u32 = 7;
// NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR
const BUFFER_DEVICE_PTR: u32 = 2;

#[repr(C)]
struct InitParams {
    width: u32,
    height: u32,
    out_grid_size: u32,
    hint_grid_size: u32,
    mode: u32,
    perf_level: u32,
    enable_external_hints: u32,
    enable_output_cost: u32,
    priv_data: *mut c_void,
    disparity_range: u32,
    enable_roi: u32,
}

#[repr(C)]
struct BufferDescriptor {
    width: u32,
    height: u32,
    usage: u32,
    format: u32,
}

#[repr(C)]
struct ExecuteInput {
    input_frame: BufferHandle,
    reference_frame: BufferHandle,
    external_hints: BufferHandle,
    disable_temporal_hints: u32,
    padding: u32,
    priv_data: *mut c_void,
    padding2: u32,
    num_rois: u32,
    roi_data: *mut c_void,
}

#[repr(C)]
struct ExecuteOutput {
    output_buffer: BufferHandle,
    output_cost_buffer: BufferHandle,
    priv_data: *mut c_void,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct BufferStride {
    x_bytes: u32,
    y_bytes: u32,
}

#[repr(C)]
#[derive(Default)]
struct StrideInfo {
    planes: [BufferStride; 3],
    num_planes: u32,
}

#[repr(C)]
struct FunctionList {
    create: Option<unsafe extern "system" fn(*mut c_void, *mut Handle) -> Status>,
    init: Option<unsafe extern "system" fn(Handle, *const InitParams) -> Status>,
    create_buffer: Option<unsafe extern "system" fn(Handle, *const BufferDescriptor, u32, *mut BufferHandle) -> Status>,
    buffer_cuarray: Option<unsafe extern "system" fn(BufferHandle) -> *mut c_void>,
    buffer_device_ptr: Option<unsafe extern "system" fn(BufferHandle) -> DevicePtr>,
    buffer_stride: Option<unsafe extern "system" fn(BufferHandle, *mut StrideInfo) -> Status>,
    set_streams: Option<unsafe extern "system" fn(Handle, CuStream, CuStream) -> Status>,
    execute: Option<unsafe extern "system" fn(Handle, *const ExecuteInput, *mut ExecuteOutput) -> Status>,
    destroy_buffer: Option<unsafe extern "system" fn(BufferHandle) -> Status>,
    destroy: Option<unsafe extern "system" fn(Handle) -> Status>,
    last_error: Option<unsafe extern "system" fn(Handle, *mut c_char, *mut u32) -> Status>,
    get_caps: Option<unsafe extern "system" fn(Handle, u32, *mut u32, *mut u32) -> Status>,
}

/// The library and its functions, checked to be all there.
struct Api {
    create: unsafe extern "system" fn(*mut c_void, *mut Handle) -> Status,
    init: unsafe extern "system" fn(Handle, *const InitParams) -> Status,
    create_buffer: unsafe extern "system" fn(Handle, *const BufferDescriptor, u32, *mut BufferHandle) -> Status,
    buffer_device_ptr: unsafe extern "system" fn(BufferHandle) -> DevicePtr,
    buffer_stride: unsafe extern "system" fn(BufferHandle, *mut StrideInfo) -> Status,
    set_streams: unsafe extern "system" fn(Handle, CuStream, CuStream) -> Status,
    execute: unsafe extern "system" fn(Handle, *const ExecuteInput, *mut ExecuteOutput) -> Status,
    destroy_buffer: unsafe extern "system" fn(BufferHandle) -> Status,
    destroy: unsafe extern "system" fn(Handle) -> Status,
    last_error: unsafe extern "system" fn(Handle, *mut c_char, *mut u32) -> Status,
    get_caps: unsafe extern "system" fn(Handle, u32, *mut u32, *mut u32) -> Status,
    /// The newest interface version the driver has, as major << 4 | minor.
    driver_version: u32,
    _lib: libloading::Library,
}

// SAFETY: plain function pointers into the driver's library, callable from any thread.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

const LIBRARY: &str = if cfg!(windows) { "nvofapi64.dll" } else { "libnvidia-opticalflow.so.1" };

fn status_name(s: Status) -> &'static str {
    match s {
        1 => "optical flow isn't available",
        2 => "this GPU has no optical flow hardware",
        3 => "no such device",
        4 => "invalid pointer",
        5 => "invalid parameter",
        6 => "invalid call",
        7 => "unsupported interface version (is the driver too old?)",
        8 => "out of GPU memory",
        9 => "not initialised",
        10 => "unsupported feature",
        _ => "error",
    }
}

impl Api {
    fn get() -> Result<&'static Api> {
        static API: OnceLock<Result<Api, String>> = OnceLock::new();
        API.get_or_init(|| Self::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load() -> Result<Self> {
        // SAFETY: the NVIDIA driver's optical flow library.
        let lib = unsafe { libloading::Library::new(LIBRARY) }
            .with_context(|| format!("the driver's optical flow library ({LIBRARY}) isn't there"))?;
        // SAFETY: the signatures are the headers'.
        unsafe {
            let max_version = *lib
                .get::<unsafe extern "system" fn(*mut u32) -> Status>(b"NvOFGetMaxSupportedApiVersion\0")
                .context("the optical flow library has no NvOFGetMaxSupportedApiVersion")?;
            let mut driver_version = 0;
            let s = max_version(&mut driver_version);
            if s != SUCCESS {
                bail!("asking the optical flow library its version: {}", status_name(s));
            }
            if driver_version < API_VERSION {
                bail!(
                    "the driver's optical flow is version {}.{}, and 2.0 is needed: update the driver",
                    driver_version >> 4,
                    driver_version & 15
                );
            }
            let create_instance = *lib
                .get::<unsafe extern "system" fn(u32, *mut FunctionList) -> Status>(b"NvOFAPICreateInstanceCuda\0")
                .context("the optical flow library has no NvOFAPICreateInstanceCuda")?;
            let mut f: FunctionList = std::mem::zeroed();
            let s = create_instance(API_VERSION, &mut f);
            if s != SUCCESS {
                bail!("opening the optical flow interface: {}", status_name(s));
            }
            let need = |name| anyhow::anyhow!("the optical flow library has no {name}");
            Ok(Self {
                create: f.create.ok_or_else(|| need("nvCreateOpticalFlowCuda"))?,
                init: f.init.ok_or_else(|| need("nvOFInit"))?,
                create_buffer: f.create_buffer.ok_or_else(|| need("nvOFCreateGPUBufferCuda"))?,
                buffer_device_ptr: f.buffer_device_ptr.ok_or_else(|| need("nvOFGPUBufferGetCUdeviceptr"))?,
                buffer_stride: f.buffer_stride.ok_or_else(|| need("nvOFGPUBufferGetStrideInfo"))?,
                set_streams: f.set_streams.ok_or_else(|| need("nvOFSetIOCudaStreams"))?,
                execute: f.execute.ok_or_else(|| need("nvOFExecute"))?,
                destroy_buffer: f.destroy_buffer.ok_or_else(|| need("nvOFDestroyGPUBufferCuda"))?,
                destroy: f.destroy.ok_or_else(|| need("nvOFDestroy"))?,
                last_error: f.last_error.ok_or_else(|| need("nvOFGetLastError"))?,
                get_caps: f.get_caps.ok_or_else(|| need("nvOFGetCaps"))?,
                driver_version,
                _lib: lib,
            })
        }
    }

    /// `s` as an error, with what the session says went wrong, if it says.
    fn check(&self, handle: Handle, s: Status, what: &str) -> Result<()> {
        if s == SUCCESS {
            return Ok(());
        }
        let mut detail = String::new();
        if !handle.is_null() {
            let mut buf = [0 as c_char; 256];
            let mut size = buf.len() as u32;
            // SAFETY: a buffer and its size.
            if unsafe { (self.last_error)(handle, buf.as_mut_ptr(), &mut size) } == SUCCESS {
                // SAFETY: nul-terminated within the buffer, or cut at its end.
                buf[255] = 0;
                detail = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().trim().to_string();
            }
        }
        if detail.is_empty() {
            bail!("{what}: {}", status_name(s));
        }
        bail!("{what}: {} ({detail})", status_name(s))
    }

    /// A session, not yet set up (for its capabilities, or `init`).
    fn open(&self, cuda: &'static Cuda) -> Result<Handle> {
        cuda.enter()?;
        let mut h = std::ptr::null_mut();
        // SAFETY: our retained context, and an out-parameter.
        let s = unsafe { (self.create)(cuda.context(), &mut h) };
        self.check(std::ptr::null_mut(), s, "starting optical flow")?;
        Ok(h)
    }

    fn caps(&self, handle: Handle, which: u32) -> Result<Vec<u32>> {
        let mut size = 0;
        // SAFETY: first the count (values null), then that many values.
        unsafe {
            self.check(
                handle,
                (self.get_caps)(handle, which, std::ptr::null_mut(), &mut size),
                "optical flow's capabilities",
            )?;
            let mut v = vec![0u32; size as usize];
            self.check(
                handle,
                (self.get_caps)(handle, which, v.as_mut_ptr(), &mut size),
                "optical flow's capabilities",
            )?;
            v.truncate(size as usize);
            Ok(v)
        }
    }
}

// ---- What Sharpsight uses. ----

/// What the GPU's optical flow hardware can do.
#[derive(Debug, Clone)]
pub struct Caps {
    /// The interface version the driver has, as (major, minor).
    pub version: (u32, u32),
    /// Output grid sizes it can do (1, 2 and 4 from Ampere on; Turing only 4).
    pub grids: Vec<u32>,
    pub min_size: (u32, u32),
    pub max_size: (u32, u32),
}

impl Caps {
    /// The finest grid it can do.
    pub fn finest_grid(&self) -> Option<u32> {
        self.grids.iter().copied().filter(|g| [1, 2, 4].contains(g)).min()
    }
}

/// How hard it searches: slower is better.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effort {
    Slow = 5,
    Medium = 10,
    Fast = 20,
}

/// Whether this GPU and driver have optical flow, and what it can do.
pub fn caps(cuda: &'static Cuda) -> Result<Caps> {
    let api = Api::get()?;
    let h = api.open(cuda)?;
    let one = |which| -> Result<u32> { api.caps(h, which)?.first().copied().context("optical flow gave no value") };
    let caps = (|| {
        Ok(Caps {
            version: (api.driver_version >> 4, api.driver_version & 15),
            grids: api.caps(h, CAPS_OUTPUT_GRID_SIZES)?,
            min_size: (one(CAPS_WIDTH_MIN)?, one(CAPS_HEIGHT_MIN)?),
            max_size: (one(CAPS_WIDTH_MAX)?, one(CAPS_HEIGHT_MAX)?),
        })
    })();
    // SAFETY: ours, set up or not.
    unsafe { (api.destroy)(h) };
    caps
}

/// A buffer the session made, and where it is.
struct Buffer {
    handle: BufferHandle,
    ptr: DevicePtr,
    pitch: usize,
}

/// A plane in CUDA memory: where it starts, bytes a row, and its size.
#[derive(Debug, Clone, Copy)]
pub struct FlowPlane {
    pub ptr: DevicePtr,
    pub pitch: usize,
    pub width: u32,
    pub height: u32,
}

/// An optical flow session for one picture size: two grey input pictures (written by the
/// caller), and the flow (and cost) from one to the other.
pub struct OpticalFlow {
    api: &'static Api,
    cuda: &'static Cuda,
    handle: Handle,
    inputs: [Buffer; 2],
    flow: Buffer,
    cost: Option<Buffer>,
    width: u32,
    height: u32,
    grid: u32,
}

// SAFETY: the session's only used by one thread at a time (it's `&mut` to run).
unsafe impl Send for OpticalFlow {}

impl OpticalFlow {
    /// A session for `width` by `height` pictures, a flow vector every `grid` pixels, on
    /// `stream` (its inputs are read and outputs written there, in its order).
    pub fn new(
        cuda: &'static Cuda,
        stream: &Stream,
        width: u32,
        height: u32,
        grid: u32,
        effort: Effort,
        cost: bool,
    ) -> Result<Self> {
        if ![1, 2, 4].contains(&grid) {
            bail!("optical flow's grid is 1, 2 or 4 pixels, not {grid}");
        }
        let api = Api::get()?;
        let handle = api.open(cuda)?;
        // From here, dropping it cleans up what's made so far.
        let mut session = PartialSession { api, handle, buffers: Vec::new() };
        let init = InitParams {
            width,
            height,
            out_grid_size: grid,
            hint_grid_size: 0,
            mode: MODE_OPTICAL_FLOW,
            perf_level: effort as u32,
            enable_external_hints: FALSE,
            enable_output_cost: if cost { TRUE } else { FALSE },
            priv_data: std::ptr::null_mut(),
            disparity_range: 0,
            enable_roi: FALSE,
        };
        // SAFETY: our session and its parameters.
        api.check(handle, unsafe { (api.init)(handle, &init) }, "setting up optical flow")?;
        api.check(
            handle,
            unsafe { (api.set_streams)(handle, stream.raw(), stream.raw()) },
            "giving optical flow a stream",
        )?;
        let (gw, gh) = (width.div_ceil(grid), height.div_ceil(grid));
        let a = session.buffer(width, height, USAGE_INPUT, FORMAT_GRAYSCALE8)?;
        let b = session.buffer(width, height, USAGE_INPUT, FORMAT_GRAYSCALE8)?;
        let flow = session.buffer(gw, gh, USAGE_OUTPUT, FORMAT_SHORT2)?;
        let cost = if cost { Some(session.buffer(gw, gh, USAGE_COST, FORMAT_UINT8)?) } else { None };
        session.buffers.clear();
        std::mem::forget(session);
        Ok(Self { api, cuda, handle, inputs: [a, b], flow, cost, width, height, grid })
    }

    /// Where to write input picture `i` (0 or 1): one byte a pixel.
    pub fn input(&self, i: usize) -> FlowPlane {
        let b = &self.inputs[i];
        FlowPlane { ptr: b.ptr, pitch: b.pitch, width: self.width, height: self.height }
    }

    /// The flow: a pair of i16s (x, y; S10.5 pixels) a grid cell.
    pub fn flow(&self) -> FlowPlane {
        FlowPlane {
            ptr: self.flow.ptr,
            pitch: self.flow.pitch,
            width: self.width.div_ceil(self.grid),
            height: self.height.div_ceil(self.grid),
        }
    }

    /// The cost, a byte a grid cell, if asked for.
    pub fn cost(&self) -> Option<FlowPlane> {
        let f = self.flow();
        self.cost.as_ref().map(|c| FlowPlane { ptr: c.ptr, pitch: c.pitch, ..f })
    }

    pub fn grid(&self) -> u32 {
        self.grid
    }

    /// Queues the flow from input `from` to input `to` (where each block of `from` is in
    /// `to`). `temporal_hints`: start from the last run's vectors (for successive frames
    /// of one scene, the same way round as last time).
    pub fn run(&mut self, from: usize, to: usize, temporal_hints: bool) -> Result<()> {
        self.cuda.enter()?;
        let input = ExecuteInput {
            input_frame: self.inputs[from].handle,
            reference_frame: self.inputs[to].handle,
            external_hints: std::ptr::null_mut(),
            disable_temporal_hints: if temporal_hints { FALSE } else { TRUE },
            padding: 0,
            priv_data: std::ptr::null_mut(),
            padding2: 0,
            num_rois: 0,
            roi_data: std::ptr::null_mut(),
        };
        let mut output = ExecuteOutput {
            output_buffer: self.flow.handle,
            output_cost_buffer: self.cost.as_ref().map_or(std::ptr::null_mut(), |c| c.handle),
            priv_data: std::ptr::null_mut(),
        };
        // SAFETY: our session and its buffers.
        let s = unsafe { (self.api.execute)(self.handle, &input, &mut output) };
        self.api.check(self.handle, s, "running optical flow")
    }
}

impl Drop for OpticalFlow {
    fn drop(&mut self) {
        let _ = self.cuda.enter();
        // SAFETY: ours; buffers before the session.
        unsafe {
            for b in self.inputs.iter().chain([&self.flow]).chain(self.cost.as_ref()) {
                (self.api.destroy_buffer)(b.handle);
            }
            (self.api.destroy)(self.handle);
        }
    }
}

/// A session being set up: destroyed, with its buffers, if setting up fails.
struct PartialSession {
    api: &'static Api,
    handle: Handle,
    buffers: Vec<BufferHandle>,
}

impl PartialSession {
    fn buffer(&mut self, width: u32, height: u32, usage: u32, format: u32) -> Result<Buffer> {
        let desc = BufferDescriptor { width, height, usage, format };
        let mut handle = std::ptr::null_mut();
        // SAFETY: our session; out-parameters.
        unsafe {
            let s = (self.api.create_buffer)(self.handle, &desc, BUFFER_DEVICE_PTR, &mut handle);
            self.api.check(self.handle, s, "making optical flow's buffers")?;
            self.buffers.push(handle);
            let mut stride = StrideInfo::default();
            self.api.check(
                self.handle,
                (self.api.buffer_stride)(handle, &mut stride),
                "optical flow's buffer layout",
            )?;
            Ok(Buffer { handle, ptr: (self.api.buffer_device_ptr)(handle), pitch: stride.planes[0].x_bytes as usize })
        }
    }
}

impl Drop for PartialSession {
    fn drop(&mut self) {
        // SAFETY: ours.
        unsafe {
            for &b in &self.buffers {
                (self.api.destroy_buffer)(b);
            }
            (self.api.destroy)(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn layouts_match_the_headers() {
        // 64-bit, natural alignment: as the C compiler lays the headers' structs out.
        assert_eq!(size_of::<InitParams>(), 48);
        assert_eq!(size_of::<BufferDescriptor>(), 16);
        assert_eq!(size_of::<ExecuteInput>(), 56);
        assert_eq!(size_of::<ExecuteOutput>(), 24);
        assert_eq!(size_of::<StrideInfo>(), 28);
        assert_eq!(size_of::<FunctionList>(), 12 * 8);
        assert_eq!(std::mem::offset_of!(ExecuteInput, priv_data), 32);
        assert_eq!(std::mem::offset_of!(ExecuteInput, roi_data), 48);
        assert_eq!(std::mem::offset_of!(InitParams, disparity_range), 40);
    }

    #[test]
    fn finest_grid_is_the_smallest_it_knows() {
        let c = |grids: Vec<u32>| Caps { version: (5, 0), grids, min_size: (32, 32), max_size: (4096, 4096) };
        assert_eq!(c(vec![1, 2, 4]).finest_grid(), Some(1));
        assert_eq!(c(vec![4]).finest_grid(), Some(4));
        assert_eq!(c(vec![]).finest_grid(), None);
    }

    /// Needs an NVIDIA GPU (run with --ignored when it's free).
    #[test]
    #[ignore]
    fn flow_finds_a_shift() {
        let cuda = Cuda::get().unwrap();
        let caps = caps(cuda).unwrap();
        eprintln!("{caps:?}");
        let grid = caps.finest_grid().unwrap();
        let stream = Stream::new(cuda).unwrap();
        let (w, h) = (256u32, 128u32);
        let mut of = OpticalFlow::new(cuda, &stream, w, h, grid, Effort::Slow, true).unwrap();
        // A textured picture (smooth noise, nothing repeating, which would make the motion
        // ambiguous), and it moved 3 pixels right and 2 down.
        let hash = |x: i32, y: i32, s: u32| -> f32 {
            let mut n = (x as u32).wrapping_mul(0x27d4_eb2d) ^ (y as u32).wrapping_mul(0x1656_67b1) ^ s;
            n ^= n >> 15;
            n = n.wrapping_mul(0x85eb_ca6b);
            n ^= n >> 13;
            (n & 0xffff) as f32 / 65535.0
        };
        let noise = |x: i32, y: i32, cell: i32, s: u32| {
            let (ix, iy) = (x.div_euclid(cell), y.div_euclid(cell));
            let (ax, ay) = (x.rem_euclid(cell) as f32 / cell as f32, y.rem_euclid(cell) as f32 / cell as f32);
            let a = hash(ix, iy, s) + (hash(ix + 1, iy, s) - hash(ix, iy, s)) * ax;
            let b = hash(ix, iy + 1, s) + (hash(ix + 1, iy + 1, s) - hash(ix, iy + 1, s)) * ax;
            a + (b - a) * ay
        };
        let pic = |dx: i32, dy: i32| -> Vec<u8> {
            let mut v = vec![0u8; (w * h) as usize];
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let (sx, sy) = (x - dx, y - dy);
                    let n = 0.6 * noise(sx, sy, 8, 1) + 0.4 * noise(sx, sy, 3, 2);
                    v[(y as u32 * w + x as u32) as usize] = (n * 255.0) as u8;
                }
            }
            v
        };
        use crate::{Copy2d, Mem};
        for (i, p) in [pic(0, 0), pic(3, 2)].iter().enumerate() {
            let dst = of.input(i);
            let c = Copy2d {
                src: Mem::Host { ptr: p.as_ptr().cast(), pitch: w as usize },
                dst: Mem::Device { ptr: dst.ptr, pitch: dst.pitch },
                row_bytes: w as usize,
                rows: h as usize,
            };
            // SAFETY: both hold the rows, and live past the sync.
            unsafe { c.enqueue(&stream).unwrap() };
            stream.sync().unwrap();
        }
        of.run(0, 1, false).unwrap();
        let f = of.flow();
        let mut out = vec![0u8; f.pitch * f.height as usize];
        let c = Copy2d {
            src: Mem::Device { ptr: f.ptr, pitch: f.pitch },
            dst: Mem::Host { ptr: out.as_mut_ptr().cast_const().cast(), pitch: f.pitch },
            row_bytes: f.width as usize * 4,
            rows: f.height as usize,
        };
        // SAFETY: as above.
        unsafe { c.enqueue(&stream).unwrap() };
        stream.sync().unwrap();
        let at = |x: u32, y: u32| {
            let o = y as usize * f.pitch + x as usize * 4;
            (
                i16::from_le_bytes([out[o], out[o + 1]]) as f32 / 32.0,
                i16::from_le_bytes([out[o + 2], out[o + 3]]) as f32 / 32.0,
            )
        };
        let (fx, fy) = at(f.width / 2, f.height / 2);
        assert!((fx - 3.0).abs() < 0.5 && (fy - 2.0).abs() < 0.5, "flow ({fx}, {fy})");
    }
}
