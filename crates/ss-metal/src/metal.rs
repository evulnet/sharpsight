use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLResourceUsage,
    MTLSize,
};

/// The kernels' source, all in one library.
const SOURCE: &str = concat!(
    include_str!("../shaders/convert.metal"),
    include_str!("../shaders/nnconv.metal"),
    include_str!("../shaders/upscale.metal"),
    include_str!("../shaders/luma.metal"),
    include_str!("../shaders/interp.metal"),
    // The deinterlacer's networks' weights, as the CUDA kernels have them (`__constant__`
    // arrays and their sizes' defines), then its kernels.
    "#define __constant__ constant\n",
    include_str!("../../ss-cuda/kernels/deint_nn.h"),
    "\n",
    include_str!("../../ss-cuda/kernels/deint_nnt.h"),
    "\n",
    include_str!("../shaders/deint.metal"),
);

/// Defines for trying the kernels' settings (`SHARPSIGHT_METAL_TUNE="NN_BLOCKS=2 X=1"`).
fn tuning() -> String {
    std::env::var("SHARPSIGHT_METAL_TUNE")
        .unwrap_or_default()
        .split_whitespace()
        .map(|d| format!("#define {}\n", d.replacen('=', " ", 1)))
        .collect()
}

/// A tuning define's value.
pub fn tuned(name: &str) -> Option<u32> {
    let v = std::env::var("SHARPSIGHT_METAL_TUNE").ok()?;
    v.split_whitespace().find_map(|d| d.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

/// The GPU, its queue and its kernels.
pub struct Metal {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: Mutex<HashMap<String, Pipeline>>,
    name: String,
}

// SAFETY: Metal's devices, queues, libraries and pipeline states are safe to use from any
// thread (Apple's "Metal's thread safety"); command buffers and encoders, which aren't,
// never leave the call that makes them.
unsafe impl Send for Metal {}
unsafe impl Sync for Metal {}

/// A compiled kernel.
#[derive(Clone)]
pub struct Pipeline {
    state: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl Metal {
    /// The system's GPU, set up once (the kernels compiled then too).
    pub fn get() -> Result<&'static Metal> {
        static M: OnceLock<Result<Metal, String>> = OnceLock::new();
        M.get_or_init(|| Self::new().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
    }

    fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal GPU")?;
        let queue = device.newCommandQueue().context("Metal wouldn't make a command queue")?;
        let started = std::time::Instant::now();
        let library = device
            .newLibraryWithSource_options_error(&NSString::from_str(&format!("{}{SOURCE}", tuning())), None)
            .map_err(|e| anyhow!("Sharpsight's Metal kernels didn't compile: {}", e.localizedDescription()))?;
        let name = device.name().to_string();
        log::info!("Metal on {name}: kernels compiled in {} ms", started.elapsed().as_millis());
        Ok(Self { device, queue, library, pipelines: Mutex::new(HashMap::new()), name })
    }

    /// The GPU's name ("Apple M4 Pro").
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The kernel `name`, made ready the first time it's asked for.
    pub fn pipeline(&self, name: &str) -> Result<Pipeline> {
        let mut map = self.pipelines.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(p) = map.get(name) {
            return Ok(p.clone());
        }
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .with_context(|| format!("no Metal kernel {name}"))?;
        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| anyhow!("Metal kernel {name}: {}", e.localizedDescription()))?;
        let p = Pipeline { state };
        map.insert(name.to_string(), p.clone());
        Ok(p)
    }

    /// A buffer of `len` bytes (at least 1) in memory the CPU and GPU share, zeroed.
    pub fn buffer(&self, len: usize) -> Result<Buffer> {
        let raw = self
            .device
            .newBufferWithLength_options(len.max(1), MTLResourceOptions::StorageModeShared)
            .with_context(|| format!("Metal wouldn't make a buffer of {len} bytes"))?;
        Ok(Buffer { raw, len })
    }

    /// A buffer holding `data`.
    pub fn buffer_with(&self, data: &[u8]) -> Result<Buffer> {
        let mut b = self.buffer(data.len())?;
        b.bytes_mut()[..data.len()].copy_from_slice(data);
        Ok(b)
    }

    /// Work to send to the GPU together: dispatches, then [`Batch::finish`].
    pub fn batch(&self) -> Result<Batch> {
        let cb = self.queue.commandBuffer().context("Metal wouldn't make a command buffer")?;
        let enc = cb.computeCommandEncoder().context("Metal wouldn't make a compute encoder")?;
        Ok(Batch { cb, enc: Some(enc) })
    }
}

/// Memory the CPU and GPU share.
pub struct Buffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

// SAFETY: a buffer's memory is plain memory; who writes it when is up to its users, as with
// any shared memory (the engine waits for the GPU before reading).
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Where kernels find it (in argument structs).
    pub fn address(&self) -> u64 {
        self.raw.gpuAddress()
    }

    fn ptr(&self) -> *mut u8 {
        self.raw.contents().as_ptr().cast()
    }

    /// Its bytes. The GPU mustn't be writing it meanwhile.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes of shared memory, ours while `self` lives.
        unsafe { std::slice::from_raw_parts(self.ptr(), self.len) }
    }

    /// Where its bytes are, for writing them through a shared handle (`Arc`).
    ///
    /// # Safety
    /// Writes through it must stay inside [`len`](Self::len) bytes, and nothing else (the
    /// GPU included) may be reading or writing those bytes meanwhile.
    pub unsafe fn contents(&self) -> *mut u8 {
        self.ptr()
    }

    /// Its bytes, to write. The GPU mustn't be using it meanwhile.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as for `bytes`, and `&mut self` means no other borrow of them here.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len) }
    }
}

/// How a dispatch uses a buffer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Use {
    Read,
    Write,
}

/// Dispatches going to the GPU in one command buffer.
pub struct Batch {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
}

impl Batch {
    /// Runs `pipeline` once for each of `width` x `height` threads, with `args` (the
    /// kernel's argument struct, at most 4 KB) as its buffer 0; `uses` are the buffers
    /// whose addresses are in it.
    pub fn dispatch(&mut self, pipeline: &Pipeline, args: &[u8], width: u32, height: u32, uses: &[(&Buffer, Use)]) {
        if width == 0 || height == 0 {
            return;
        }
        let w = pipeline.state.threadExecutionWidth();
        let group = MTLSize { width: w, height: (pipeline.state.maxTotalThreadsPerThreadgroup() / w).min(8), depth: 1 };
        let grid = MTLSize { width: width as usize, height: height as usize, depth: 1 };
        self.bind(pipeline, args, uses).dispatchThreads_threadsPerThreadgroup(grid, group);
    }

    /// Runs `pipeline` as `groups` threadgroups of `threads` threads (across, down), for
    /// kernels that share out work by threadgroup and SIMD group.
    pub fn dispatch_groups(
        &mut self,
        pipeline: &Pipeline,
        args: &[u8],
        groups: (u32, u32),
        threads: (u32, u32),
        uses: &[(&Buffer, Use)],
    ) {
        if groups.0 == 0 || groups.1 == 0 {
            return;
        }
        let g = MTLSize { width: groups.0 as usize, height: groups.1 as usize, depth: 1 };
        let t = MTLSize { width: threads.0 as usize, height: threads.1 as usize, depth: 1 };
        self.bind(pipeline, args, uses).dispatchThreadgroups_threadsPerThreadgroup(g, t);
    }

    fn bind(
        &mut self,
        pipeline: &Pipeline,
        args: &[u8],
        uses: &[(&Buffer, Use)],
    ) -> &Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        let enc = self.enc.as_ref().expect("not finished");
        enc.setComputePipelineState(&pipeline.state);
        // SAFETY: `args` is valid for its length for this call; Metal copies it.
        unsafe {
            enc.setBytes_length_atIndex(NonNull::new(args.as_ptr() as *mut c_void).expect("not null"), args.len(), 0);
        }
        for (b, u) in uses {
            let usage = match u {
                Use::Read => MTLResourceUsage::Read,
                Use::Write => MTLResourceUsage::Read | MTLResourceUsage::Write,
            };
            enc.useResource_usage(ProtocolObject::from_ref(&*b.raw), usage);
        }
        enc
    }

    /// Sends it all and waits for the GPU to finish: its time, ms.
    pub fn finish(mut self) -> Result<f32> {
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
        self.cb.commit();
        self.cb.waitUntilCompleted();
        if self.cb.status() != MTLCommandBufferStatus::Completed {
            let why = self.cb.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            bail!("the GPU's work failed: {why}");
        }
        let (start, end) = (self.cb.GPUStartTime(), self.cb.GPUEndTime());
        Ok(((end - start) * 1000.0) as f32)
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        // Unfinished (an error on the way): the encoder must still be ended.
        if let Some(enc) = self.enc.take() {
            enc.endEncoding();
        }
    }
}

/// A kernel's argument struct, laid out as Metal lays out the C struct it mirrors
/// (pointers on 8 bytes, the rest on 4).
#[derive(Default)]
pub struct Args(Vec<u8>);

impl Args {
    pub fn new() -> Self {
        Self::default()
    }

    /// The struct's bytes so far (as a struct that's `Yuv` first: `yuv` is its bytes).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self(bytes.to_vec())
    }

    fn align(&mut self, n: usize) {
        self.0.resize(self.0.len().next_multiple_of(n), 0);
    }

    pub fn ptr(mut self, b: &Buffer) -> Self {
        self.align(8);
        self.0.extend_from_slice(&b.address().to_ne_bytes());
        self
    }

    /// A pointer that may be null.
    pub fn ptr_or_null(mut self, b: Option<&Buffer>) -> Self {
        self.align(8);
        self.0.extend_from_slice(&b.map_or(0, Buffer::address).to_ne_bytes());
        self
    }

    pub fn i32(mut self, v: i32) -> Self {
        self.align(4);
        self.0.extend_from_slice(&v.to_ne_bytes());
        self
    }

    pub fn u32(mut self, v: u32) -> Self {
        self.align(4);
        self.0.extend_from_slice(&v.to_ne_bytes());
        self
    }

    pub fn f32(mut self, v: f32) -> Self {
        self.align(4);
        self.0.extend_from_slice(&v.to_ne_bytes());
        self
    }

    /// The end of a struct within the struct (one holding pointers ends on 8).
    pub fn end_struct(mut self) -> Self {
        self.align(8);
        self
    }

    /// The bytes, ending on 8 (the struct's size, as it holds pointers).
    pub fn done(mut self) -> Vec<u8> {
        self.align(8);
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sharpsight_cuda::kernels::{ChromaLocation, Colours, Target, YUV_ARGS_BYTES, YuvMatrix, YuvPicture};

    /// The `ToRgbArgs` the kernels take.
    fn to_rgb_args(yuv: &[u8; YUV_ARGS_BYTES], out: u64, pitch: i32, dither: f32, frame: u32) -> Vec<u8> {
        let mut a = yuv.to_vec();
        a.extend_from_slice(&out.to_ne_bytes());
        a.extend_from_slice(&pitch.to_ne_bytes());
        a.extend_from_slice(&dither.to_ne_bytes());
        a.extend_from_slice(&frame.to_ne_bytes());
        a.extend_from_slice(&0u32.to_ne_bytes());
        a
    }

    #[test]
    fn the_kernels_compile_and_convert_greys() {
        let m = Metal::get().expect("Metal");
        for k in ["luma_proxy", "yuv_to_rgba8", "yuv_to_rgb10a2", "yuv_to_rgbaf16", "yuv_to_rgba8_thumb"] {
            m.pipeline(k).expect(k);
        }
        // 8x2 limited-range 4:2:0: luma 16 (black) to 235 (white) across, neutral chroma.
        let (w, h) = (8u32, 2u32);
        let mut y = m.buffer(16).unwrap();
        let mut u = m.buffer(4).unwrap();
        let mut v = m.buffer(4).unwrap();
        let codes: Vec<u8> = (0..8).map(|i| (16 + i * 219 / 7) as u8).collect();
        y.bytes_mut()[..8].copy_from_slice(&codes);
        y.bytes_mut()[8..].copy_from_slice(&codes);
        u.bytes_mut().fill(128);
        v.bytes_mut().fill(128);
        let out = m.buffer((w * h * 4) as usize).unwrap();
        let pic = YuvPicture {
            planes: [y.address(), u.address(), v.address()],
            pitches: [8, 4, 4],
            width: w,
            height: h,
            bytes: 1,
            bits: 8,
            msb_aligned: false,
            chroma_shift: (1, 1),
            interleaved: false,
            matrix: YuvMatrix::Bt709,
            full_range: false,
            chroma_location: ChromaLocation::Left,
            colours: Colours::default(),
            proxy: 0,
        };
        let args = to_rgb_args(&pic.args_bytes(&Target::SDR, 0), out.address(), (w * 4) as i32, 0.0, 0);
        assert_eq!(args.len(), 240);
        let mut b = m.batch().unwrap();
        let uses = [(&y, Use::Read), (&u, Use::Read), (&v, Use::Read), (&out, Use::Write)];
        b.dispatch(&m.pipeline("yuv_to_rgba8").unwrap(), &args, w, h, &uses);
        b.finish().unwrap();
        let px = out.bytes();
        for i in 0..8 {
            let want = (i * 255 + 3) / 7;
            let got = &px[i * 4..i * 4 + 4];
            assert!(got[..3].iter().all(|&c| (c as i32 - want as i32).abs() <= 1), "pixel {i}: {got:?}, wanted {want}");
            assert_eq!(got[3], 255);
        }
    }
}
