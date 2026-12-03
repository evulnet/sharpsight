//! The parts of the Video Effects SDK's C API used here, as declared in NVIDIA's
//! nvVideoEffects.h, nvCVImage.h and nvCVStatus.h (MIT licensed, in
//! github.com/NVIDIA-Maxine/Maxine-VFX-SDK, nvvfx/include).

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type Status = c_int;
pub type Handle = *mut c_void;
pub type CuStream = *mut c_void;

pub const SUCCESS: Status = 0;

/// `NvCVImage_PixelFormat` (the SDK isn't built with RTX_CAMERA_IMAGE).
pub mod format {
    pub const RGBA: i32 = 6;
    pub const BGRA: i32 = 7;
    pub const YUV420: i32 = 10;
}

/// `NvCVImage_ComponentType`.
pub mod component {
    pub const U8: i32 = 1;
    pub const U32: i32 = 5;
}

/// The `planar` field, or the layout argument.
pub mod layout {
    pub const CHUNKY: u32 = 0;
    /// `NVCV_NV12`: luma, then interleaved chroma (U then V).
    pub const NV12: u32 = 7;
}

/// The `gpuMem` field, or the memSpace argument.
pub mod memory {
    pub const CPU: u32 = 0;
    pub const GPU: u32 = 1;
}

/// The `colorspace` field (for YUV): an OR of these.
pub mod colorspace {
    pub const BT601: u8 = 0x00;
    pub const BT709: u8 = 0x01;
    pub const BT2020: u8 = 0x02;
    pub const FULL_RANGE: u8 = 0x04;
    /// Chroma sited on the luma samples horizontally, as most video is (MPEG-2).
    pub const CHROMA_COSITED: u8 = 0x00;
}

/// `NvCVImage`.
#[repr(C)]
pub struct NvCvImage {
    pub width: c_uint,
    pub height: c_uint,
    pub pitch: c_int,
    pub pixel_format: i32,
    pub component_type: i32,
    pub pixel_bytes: u8,
    pub component_bytes: u8,
    pub num_components: u8,
    pub planar: u8,
    pub gpu_mem: u8,
    pub colorspace: u8,
    pub reserved: [u8; 2],
    pub pixels: *mut c_void,
    pub delete_ptr: *mut c_void,
    pub delete_proc: Option<unsafe extern "C" fn(*mut c_void)>,
    pub buffer_bytes: u64,
}

impl NvCvImage {
    pub fn empty() -> Self {
        // SAFETY: all-zero is the SDK's empty image (what its default constructor makes).
        unsafe { std::mem::zeroed() }
    }
}

/// Entry points, found in the SDK's libraries when it's loaded.
pub struct Fns {
    pub get_version: unsafe extern "C" fn(*mut c_uint) -> Status,
    pub create_effect: unsafe extern "C" fn(*const c_char, *mut Handle) -> Status,
    pub destroy_effect: unsafe extern "C" fn(Handle),
    pub set_u32: unsafe extern "C" fn(Handle, *const c_char, c_uint) -> Status,
    pub set_f32: unsafe extern "C" fn(Handle, *const c_char, f32) -> Status,
    pub set_image: unsafe extern "C" fn(Handle, *const c_char, *mut NvCvImage) -> Status,
    pub set_cuda_stream: unsafe extern "C" fn(Handle, *const c_char, CuStream) -> Status,
    pub get_string: unsafe extern "C" fn(Handle, *const c_char, *mut *const c_char) -> Status,
    pub load: unsafe extern "C" fn(Handle) -> Status,
    pub run: unsafe extern "C" fn(Handle, c_int) -> Status,
    pub stream_create: unsafe extern "C" fn(*mut CuStream) -> Status,
    pub stream_destroy: unsafe extern "C" fn(CuStream) -> Status,

    pub image_init:
        unsafe extern "C" fn(*mut NvCvImage, c_uint, c_uint, c_int, *mut c_void, i32, i32, c_uint, c_uint) -> Status,
    pub image_alloc: unsafe extern "C" fn(*mut NvCvImage, c_uint, c_uint, i32, i32, c_uint, c_uint, c_uint) -> Status,
    pub image_dealloc: unsafe extern "C" fn(*mut NvCvImage),
    pub image_transfer: unsafe extern "C" fn(*const NvCvImage, *mut NvCvImage, f32, CuStream, *mut NvCvImage) -> Status,
    pub error_string: unsafe extern "C" fn(Status) -> *const c_char,

    /// From the driver's CUDA (nvcuda.dll, libcuda.so.1), in the device's primary context:
    /// the one the SDK's CUDA runtime uses, and the decoder's.
    pub cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    pub cu_device_get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int,
    pub cu_primary_ctx_retain: unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int,
    pub cu_ctx_set_current: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> c_int,
    pub cu_memset_d8: unsafe extern "C" fn(u64, u8, usize) -> c_int,
    pub cu_memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
}
