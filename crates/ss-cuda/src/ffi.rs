//! The parts of the CUDA driver API used here, as cuda.h declares them.

use std::ffi::{c_char, c_int, c_uint, c_void};

use anyhow::{Result, bail};

pub type CuResult = c_int;
pub type CuStream = *mut c_void;
pub type DevicePtr = u64;

pub const ATTR_COMPUTE_MAJOR: c_int = 75;
pub const ATTR_COMPUTE_MINOR: c_int = 76;
pub const MEMORY_HOST: c_int = 1;
pub const MEMORY_DEVICE: c_int = 2;
/// `CU_MEMHOSTALLOC_PORTABLE`: usable from any context.
pub const HOST_ALLOC_PORTABLE: c_uint = 1;
pub const HANDLE_TYPE_OPAQUE_FD: c_int = 1;
pub const HANDLE_TYPE_OPAQUE_WIN32: c_int = 2;
pub const HANDLE_TYPE_D3D12_RESOURCE: c_int = 5;
pub const EXTERNAL_MEMORY_DEDICATED: c_uint = 1;

#[repr(C)]
pub struct Memcpy2d {
    pub src_x_in_bytes: usize,
    pub src_y: usize,
    pub src_memory_type: c_int,
    pub src_host: *const c_void,
    pub src_device: DevicePtr,
    pub src_array: *mut c_void,
    pub src_pitch: usize,
    pub dst_x_in_bytes: usize,
    pub dst_y: usize,
    pub dst_memory_type: c_int,
    pub dst_host: *mut c_void,
    pub dst_device: DevicePtr,
    pub dst_array: *mut c_void,
    pub dst_pitch: usize,
    pub width_in_bytes: usize,
    pub height: usize,
}

/// `CUDA_EXTERNAL_MEMORY_HANDLE_DESC`: the handle union is a Win32 handle and name, or (on
/// Linux) a file descriptor in its first four bytes.
#[repr(C)]
pub struct ExternalMemoryHandleDesc {
    pub kind: c_int,
    pub handle: *mut c_void,
    pub name: *const c_void,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

#[repr(C)]
pub struct ExternalMemoryBufferDesc {
    pub offset: u64,
    pub size: u64,
    pub flags: c_uint,
    pub reserved: [c_uint; 16],
}

pub struct Fns {
    pub init: unsafe extern "system" fn(c_uint) -> CuResult,
    pub driver_get_version: unsafe extern "system" fn(*mut c_int) -> CuResult,
    pub get_error_name: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
    pub device_get: unsafe extern "system" fn(*mut c_int, c_int) -> CuResult,
    pub device_get_name: unsafe extern "system" fn(*mut c_char, c_int, c_int) -> CuResult,
    pub device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, c_int) -> CuResult,
    pub device_get_uuid: unsafe extern "system" fn(*mut [u8; 16], c_int) -> CuResult,
    pub primary_ctx_retain: unsafe extern "system" fn(*mut *mut c_void, c_int) -> CuResult,
    pub ctx_set_current: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub ctx_synchronize: unsafe extern "system" fn() -> CuResult,
    pub mem_get_info: unsafe extern "system" fn(*mut usize, *mut usize) -> CuResult,

    pub stream_create: unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult,
    pub stream_destroy: unsafe extern "system" fn(CuStream) -> CuResult,
    pub stream_synchronize: unsafe extern "system" fn(CuStream) -> CuResult,
    pub stream_query: unsafe extern "system" fn(CuStream) -> CuResult,
    pub event_create: unsafe extern "system" fn(*mut *mut c_void, c_uint) -> CuResult,
    pub event_destroy: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub event_record: unsafe extern "system" fn(*mut c_void, CuStream) -> CuResult,
    pub event_query: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub event_synchronize: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub event_elapsed_time: unsafe extern "system" fn(*mut f32, *mut c_void, *mut c_void) -> CuResult,

    pub mem_alloc: unsafe extern "system" fn(*mut DevicePtr, usize) -> CuResult,
    pub mem_free: unsafe extern "system" fn(DevicePtr) -> CuResult,
    pub mem_host_alloc: unsafe extern "system" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub mem_free_host: unsafe extern "system" fn(*mut c_void) -> CuResult,
    pub memcpy_2d_async: unsafe extern "system" fn(*const Memcpy2d, CuStream) -> CuResult,
    pub memset_d8_async: unsafe extern "system" fn(DevicePtr, u8, usize, CuStream) -> CuResult,

    pub module_load_data: unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> CuResult,
    pub module_get_function: unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> CuResult,
    #[allow(clippy::type_complexity)]
    pub launch_kernel: unsafe extern "system" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,

    pub import_external_memory:
        unsafe extern "system" fn(*mut *mut c_void, *const ExternalMemoryHandleDesc) -> CuResult,
    pub external_memory_get_mapped_buffer:
        unsafe extern "system" fn(*mut DevicePtr, *mut c_void, *const ExternalMemoryBufferDesc) -> CuResult,
    pub destroy_external_memory: unsafe extern "system" fn(*mut c_void) -> CuResult,
}

impl Fns {
    pub fn resolve(lib: &libloading::Library) -> Result<Self> {
        fn find<T: Copy>(lib: &libloading::Library, names: &[&str]) -> Result<T> {
            for name in names {
                let symbol = format!("{name}\0");
                // SAFETY: the type is the one cuda.h declares for `name`.
                if let Ok(s) = unsafe { lib.get::<T>(symbol.as_bytes()) } {
                    return Ok(*s);
                }
            }
            bail!("the NVIDIA driver has no {} (is it too old?)", names[0])
        }
        Ok(Self {
            init: find(lib, &["cuInit"])?,
            driver_get_version: find(lib, &["cuDriverGetVersion"])?,
            get_error_name: find(lib, &["cuGetErrorName"])?,
            device_get: find(lib, &["cuDeviceGet"])?,
            device_get_name: find(lib, &["cuDeviceGetName"])?,
            device_get_attribute: find(lib, &["cuDeviceGetAttribute"])?,
            device_get_uuid: find(lib, &["cuDeviceGetUuid_v2", "cuDeviceGetUuid"])?,
            primary_ctx_retain: find(lib, &["cuDevicePrimaryCtxRetain"])?,
            ctx_set_current: find(lib, &["cuCtxSetCurrent"])?,
            ctx_synchronize: find(lib, &["cuCtxSynchronize"])?,
            mem_get_info: find(lib, &["cuMemGetInfo_v2"])?,
            stream_create: find(lib, &["cuStreamCreate"])?,
            stream_destroy: find(lib, &["cuStreamDestroy_v2"])?,
            stream_synchronize: find(lib, &["cuStreamSynchronize"])?,
            stream_query: find(lib, &["cuStreamQuery"])?,
            event_create: find(lib, &["cuEventCreate"])?,
            event_destroy: find(lib, &["cuEventDestroy_v2"])?,
            event_record: find(lib, &["cuEventRecord"])?,
            event_query: find(lib, &["cuEventQuery"])?,
            event_synchronize: find(lib, &["cuEventSynchronize"])?,
            event_elapsed_time: find(lib, &["cuEventElapsedTime_v2", "cuEventElapsedTime"])?,
            mem_alloc: find(lib, &["cuMemAlloc_v2"])?,
            mem_free: find(lib, &["cuMemFree_v2"])?,
            mem_host_alloc: find(lib, &["cuMemHostAlloc"])?,
            mem_free_host: find(lib, &["cuMemFreeHost"])?,
            memcpy_2d_async: find(lib, &["cuMemcpy2DAsync_v2"])?,
            memset_d8_async: find(lib, &["cuMemsetD8Async"])?,
            module_load_data: find(lib, &["cuModuleLoadData"])?,
            module_get_function: find(lib, &["cuModuleGetFunction"])?,
            launch_kernel: find(lib, &["cuLaunchKernel"])?,
            import_external_memory: find(lib, &["cuImportExternalMemory"])?,
            external_memory_get_mapped_buffer: find(lib, &["cuExternalMemoryGetMappedBuffer"])?,
            destroy_external_memory: find(lib, &["cuDestroyExternalMemory"])?,
        })
    }
}
