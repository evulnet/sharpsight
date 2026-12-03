//! GPU memory, page-locked host memory (which the GPU copies to and from directly), memory
//! imported from another API (D3D12, Vulkan), and copies between them.

use std::ffi::c_void;

use anyhow::Result;

use crate::ffi::{self, DevicePtr};
use crate::{Cuda, Stream};

/// Memory CUDA allocated on the GPU.
pub struct DeviceBuffer {
    cuda: &'static Cuda,
    ptr: DevicePtr,
    len: usize,
}

// SAFETY: an address in GPU memory; who uses it when is up to the owner.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new(cuda: &'static Cuda, len: usize) -> Result<Self> {
        cuda.enter()?;
        let mut ptr = 0;
        // SAFETY: an out-parameter.
        cuda.check(
            unsafe { (cuda.fns.mem_alloc)(&mut ptr, len.max(1)) },
            &format!("allocating {} MB of GPU memory", len.div_ceil(1 << 20)),
        )?;
        Ok(Self { cuda, ptr, len })
    }

    /// `rows` rows of `row_bytes`, each starting at a multiple of 256 bytes (as the SDK,
    /// the kernels and wgpu's buffer copies all like). Returns the buffer and the pitch.
    pub fn rows(cuda: &'static Cuda, row_bytes: usize, rows: usize) -> Result<(Self, usize)> {
        let pitch = row_bytes.next_multiple_of(256);
        Ok((Self::new(cuda, pitch * rows)?, pitch))
    }

    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn mem(&self, pitch: usize) -> Mem {
        Mem::Device { ptr: self.ptr, pitch }
    }

    /// Sets every byte to `value`, on `stream`.
    pub fn fill(&self, value: u8, stream: &Stream) -> Result<()> {
        // SAFETY: our own allocation, `len` bytes.
        self.cuda.check(
            unsafe { (self.cuda.fns.memset_d8_async)(self.ptr, value, self.len, stream.raw()) },
            "clearing GPU memory",
        )
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: ours, no longer used (callers finish their GPU work with it first).
        unsafe {
            (self.cuda.fns.ctx_set_current)(self.cuda.context());
            (self.cuda.fns.mem_free)(self.ptr);
        }
    }
}

/// Page-locked host memory: the GPU copies to and from it directly, and asynchronously.
pub struct PinnedBuffer {
    cuda: &'static Cuda,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain memory; who uses it when is up to the owner.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(cuda: &'static Cuda, len: usize) -> Result<Self> {
        cuda.enter()?;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: an out-parameter.
        cuda.check(
            unsafe { (cuda.fns.mem_host_alloc)(&mut ptr, len.max(1), ffi::HOST_ALLOC_PORTABLE) },
            &format!("allocating {} MB of page-locked memory", len.div_ceil(1 << 20)),
        )?;
        Ok(Self { cuda, ptr: ptr.cast(), len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn mem(&self, pitch: usize) -> Mem {
        Mem::Host { ptr: self.ptr.cast(), pitch }
    }

    /// Its bytes. Only read them once the GPU's copies into it are done.
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: our allocation of `len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: our allocation of `len` bytes, borrowed mutably.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: ours, no longer used.
        unsafe { (self.cuda.fns.mem_free_host)(self.ptr.cast()) };
    }
}

/// Memory another API allocated (a D3D12 resource, a Vulkan allocation), opened in CUDA.
pub struct ImportedBuffer {
    cuda: &'static Cuda,
    memory: *mut c_void,
    ptr: DevicePtr,
    len: usize,
}

// SAFETY: as for DeviceBuffer.
unsafe impl Send for ImportedBuffer {}
unsafe impl Sync for ImportedBuffer {}

impl ImportedBuffer {
    /// A D3D12 resource, by a shared NT handle to it (which the caller closes when it likes:
    /// the import holds its own reference).
    ///
    /// # Safety
    /// `handle` must be a shared handle to a committed resource of at least `len` bytes on
    /// this GPU.
    pub unsafe fn d3d12(cuda: &'static Cuda, handle: *mut c_void, len: usize) -> Result<Self> {
        // SAFETY: passed on from the caller.
        unsafe { Self::import(cuda, ffi::HANDLE_TYPE_D3D12_RESOURCE, handle, len, ffi::EXTERNAL_MEMORY_DEDICATED) }
    }

    /// A Vulkan allocation, by an opaque file descriptor (which CUDA then owns).
    ///
    /// # Safety
    /// `fd` must be an exported memory object of at least `len` bytes on this GPU.
    pub unsafe fn opaque_fd(cuda: &'static Cuda, fd: i32, len: usize, dedicated: bool) -> Result<Self> {
        let flags = if dedicated { ffi::EXTERNAL_MEMORY_DEDICATED } else { 0 };
        // SAFETY: passed on from the caller.
        unsafe { Self::import(cuda, ffi::HANDLE_TYPE_OPAQUE_FD, fd as isize as *mut c_void, len, flags) }
    }

    /// A Vulkan allocation, by an opaque Win32 handle (which the caller closes when it
    /// likes: the import holds its own reference).
    ///
    /// # Safety
    /// `handle` must be an exported memory object of at least `len` bytes on this GPU.
    pub unsafe fn opaque_win32(cuda: &'static Cuda, handle: *mut c_void, len: usize, dedicated: bool) -> Result<Self> {
        let flags = if dedicated { ffi::EXTERNAL_MEMORY_DEDICATED } else { 0 };
        // SAFETY: passed on from the caller.
        unsafe { Self::import(cuda, ffi::HANDLE_TYPE_OPAQUE_WIN32, handle, len, flags) }
    }

    unsafe fn import(cuda: &'static Cuda, kind: i32, handle: *mut c_void, len: usize, flags: u32) -> Result<Self> {
        cuda.enter()?;
        let desc = ffi::ExternalMemoryHandleDesc {
            kind,
            handle,
            name: std::ptr::null(),
            size: len as u64,
            flags,
            reserved: [0; 16],
        };
        let mut memory = std::ptr::null_mut();
        // SAFETY: the caller vouches for the handle.
        cuda.check(unsafe { (cuda.fns.import_external_memory)(&mut memory, &desc) }, "opening shared GPU memory")?;
        let buffer = ffi::ExternalMemoryBufferDesc { offset: 0, size: len as u64, flags: 0, reserved: [0; 16] };
        let mut ptr = 0;
        // SAFETY: maps the memory just imported.
        let mapped = unsafe { (cuda.fns.external_memory_get_mapped_buffer)(&mut ptr, memory, &buffer) };
        if let Err(e) = cuda.check(mapped, "mapping shared GPU memory") {
            // SAFETY: just imported, not used.
            unsafe { (cuda.fns.destroy_external_memory)(memory) };
            return Err(e);
        }
        Ok(Self { cuda, memory, ptr, len })
    }

    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for ImportedBuffer {
    fn drop(&mut self) {
        // SAFETY: ours, no longer used. The mapping is freed with cuMemFree, then the import.
        unsafe {
            (self.cuda.fns.ctx_set_current)(self.cuda.context());
            (self.cuda.fns.mem_free)(self.ptr);
            (self.cuda.fns.destroy_external_memory)(self.memory);
        }
    }
}

/// One end of a copy: rows of bytes, `pitch` apart, in GPU or host memory.
#[derive(Debug, Clone, Copy)]
pub enum Mem {
    Device { ptr: DevicePtr, pitch: usize },
    Host { ptr: *const c_void, pitch: usize },
}

/// A copy of `rows` rows of `row_bytes` bytes.
pub struct Copy2d {
    pub src: Mem,
    pub dst: Mem,
    pub row_bytes: usize,
    pub rows: usize,
}

impl Copy2d {
    /// Queues the copy on `stream`.
    ///
    /// # Safety
    /// Both ends must hold `rows` rows of `row_bytes` at their pitch, and stay valid (and,
    /// for the destination, unread) until the copy is done.
    pub unsafe fn enqueue(&self, stream: &Stream) -> Result<()> {
        let mut c = ffi::Memcpy2d {
            src_x_in_bytes: 0,
            src_y: 0,
            src_memory_type: 0,
            src_host: std::ptr::null(),
            src_device: 0,
            src_array: std::ptr::null_mut(),
            src_pitch: 0,
            dst_x_in_bytes: 0,
            dst_y: 0,
            dst_memory_type: 0,
            dst_host: std::ptr::null_mut(),
            dst_device: 0,
            dst_array: std::ptr::null_mut(),
            dst_pitch: 0,
            width_in_bytes: self.row_bytes,
            height: self.rows,
        };
        match self.src {
            Mem::Device { ptr, pitch } => {
                (c.src_memory_type, c.src_device, c.src_pitch) = (ffi::MEMORY_DEVICE, ptr, pitch)
            }
            Mem::Host { ptr, pitch } => (c.src_memory_type, c.src_host, c.src_pitch) = (ffi::MEMORY_HOST, ptr, pitch),
        }
        match self.dst {
            Mem::Device { ptr, pitch } => {
                (c.dst_memory_type, c.dst_device, c.dst_pitch) = (ffi::MEMORY_DEVICE, ptr, pitch)
            }
            Mem::Host { ptr, pitch } => {
                (c.dst_memory_type, c.dst_host, c.dst_pitch) = (ffi::MEMORY_HOST, ptr as *mut c_void, pitch)
            }
        }
        let cuda = stream.cuda();
        // SAFETY: the caller vouches for both ends.
        cuda.check(unsafe { (cuda.fns.memcpy_2d_async)(&c, stream.raw()) }, "copying a frame")
    }
}
