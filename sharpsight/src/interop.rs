//! GPU memory shared by CUDA and the display (Vulkan), so a finished frame goes from the
//! engine to the screen without leaving the GPU: CUDA copies it into a buffer the display
//! then copies into its texture, instead of a round trip through system memory.
//!
//! Only where the display's Vulkan, on the GPU CUDA's using, can export its memory (to a
//! Win32 handle, or a file descriptor on Linux). `SHARPSIGHT_NO_SHARE` turns it off.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use ash::vk;
use sharpsight_cuda::{Cuda, DevicePtr, ImportedBuffer};
use wgpu::hal::api::Vulkan;

#[cfg(windows)]
const KIND: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32;
#[cfg(not(windows))]
const KIND: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;

/// Makes shared buffers on the display's device.
pub struct Sharer {
    cuda: &'static Cuda,
    device: wgpu::Device,
    raw: ash::Device,
    instance: ash::Instance,
    memory: vk::PhysicalDeviceMemoryProperties,
}

/// A buffer both CUDA (at [`ptr`](Self::ptr)) and the display ([`buffer`](Self::buffer))
/// see.
pub struct SharedBuffer {
    // Before `buffer`: CUDA lets go of the memory before Vulkan frees it.
    cuda: ImportedBuffer,
    pub buffer: wgpu::Buffer,
    len: usize,
}

impl SharedBuffer {
    pub fn ptr(&self) -> DevicePtr {
        self.cuda.ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }
}

impl Sharer {
    /// For `device`, if it can share with CUDA (else why not).
    pub fn new(device: &wgpu::Device) -> Result<Arc<Self>> {
        if std::env::var_os("SHARPSIGHT_NO_SHARE").is_some() {
            bail!("turned off by SHARPSIGHT_NO_SHARE");
        }
        let cuda = Cuda::get()?;
        let wanted = if cfg!(windows) {
            wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32
        } else {
            wgpu::Features::VULKAN_EXTERNAL_MEMORY_FD
        };
        if !device.features().contains(wanted) && !device_has_extension(device) {
            bail!("the display can't share its memory");
        }
        // SAFETY: only handles are taken out of it, and nothing of wgpu's is destroyed.
        let hal = unsafe { device.as_hal::<Vulkan>() }.context("the display isn't on Vulkan")?;
        let raw = hal.raw_device().clone();
        let instance = hal.shared_instance().raw_instance().clone();
        let physical = hal.raw_physical_device();
        drop(hal);
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        // SAFETY: a query into structs of ours.
        unsafe { instance.get_physical_device_properties2(physical, &mut props) };
        let _ = props;
        if id.device_uuid != cuda.uuid()? {
            bail!("the display's on another GPU");
        }
        // SAFETY: a plain query.
        let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
        Ok(Arc::new(Self { cuda, device: device.clone(), raw, instance, memory }))
    }

    /// A buffer of at least `len` bytes, in the GPU's own memory.
    pub fn buffer(&self, len: usize) -> Result<SharedBuffer> {
        let dev = &self.raw;
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(KIND);
        let info = vk::BufferCreateInfo::default()
            .size(len as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: a valid description; the buffer's destroyed below, or by wgpu's drop.
        let buffer = unsafe { dev.create_buffer(&info, None) }.context("making a shared buffer")?;
        let destroy_buffer = || unsafe { dev.destroy_buffer(buffer, None) };
        // SAFETY: our buffer.
        let need = unsafe { dev.get_buffer_memory_requirements(buffer) };
        let Some(kind) = self.memory.memory_types_as_slice().iter().enumerate().position(|(i, t)| {
            need.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }) else {
            destroy_buffer();
            bail!("no GPU memory to share");
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(KIND);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(kind as u32)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        // SAFETY: a valid description, for our buffer.
        let memory = match unsafe { dev.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                destroy_buffer();
                bail!("allocating shared GPU memory: {e}");
            }
        };
        let free = || unsafe {
            dev.destroy_buffer(buffer, None);
            dev.free_memory(memory, None);
        };
        // SAFETY: fresh memory, big enough, for this buffer.
        if let Err(e) = unsafe { dev.bind_buffer_memory(buffer, memory, 0) } {
            free();
            bail!("binding shared GPU memory: {e}");
        }
        let cuda = match self.export(memory, need.size as usize) {
            Ok(c) => c,
            Err(e) => {
                free();
                return Err(e);
            }
        };
        let raw = dev.clone();
        let drop_vulkan = Box::new(move || {
            // SAFETY: wgpu's done with the buffer (this runs when it drops it), and CUDA's
            // import was dropped first.
            unsafe {
                raw.destroy_buffer(buffer, None);
                raw.free_memory(memory, None);
            }
        });
        // SAFETY: the buffer's ours; it outlives the hal buffer, being destroyed by its drop.
        let hal = unsafe { wgpu::hal::vulkan::Buffer::from_raw_externally_owned(buffer, drop_vulkan) };
        // SAFETY: made on this device, as described, bound to memory, and not empty.
        let buffer = unsafe {
            self.device.create_buffer_from_hal::<Vulkan>(
                hal,
                &wgpu::BufferDescriptor {
                    label: Some("shared frame"),
                    size: len as u64,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            )
        };
        Ok(SharedBuffer { cuda, buffer, len })
    }

    /// `memory` (an allocation of `size` bytes), opened in CUDA.
    fn export(&self, memory: vk::DeviceMemory, size: usize) -> Result<ImportedBuffer> {
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn CloseHandle(handle: isize) -> i32;
            }
            let win32 = ash::khr::external_memory_win32::Device::new(&self.instance, &self.raw);
            let info = vk::MemoryGetWin32HandleInfoKHR::default().memory(memory).handle_type(KIND);
            // SAFETY: our exportable memory.
            let handle = unsafe { win32.get_memory_win32_handle(&info) }.context("sharing GPU memory")?;
            // SAFETY: a handle to `size` bytes on CUDA's GPU (checked by UUID); the import
            // holds its own reference, so ours is closed either way.
            let imported = unsafe { ImportedBuffer::opaque_win32(self.cuda, handle as *mut _, size, true) };
            // SAFETY: our handle, no longer needed.
            unsafe { CloseHandle(handle) };
            imported
        }
        #[cfg(not(windows))]
        {
            let fd = ash::khr::external_memory_fd::Device::new(&self.instance, &self.raw);
            let info = vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(KIND);
            // SAFETY: our exportable memory.
            let fd = unsafe { fd.get_memory_fd(&info) }.context("sharing GPU memory")?;
            // SAFETY: `size` bytes on CUDA's GPU (checked by UUID); CUDA owns the fd if it
            // takes it.
            let imported = unsafe { ImportedBuffer::opaque_fd(self.cuda, fd, size, true) };
            if imported.is_err() {
                // SAFETY: ours still, as the import failed.
                unsafe { libc_close(fd) };
            }
            imported
        }
    }
}

#[cfg(not(windows))]
unsafe fn libc_close(fd: i32) {
    unsafe extern "C" {
        fn close(fd: i32) -> i32;
    }
    // SAFETY: passed on from the caller.
    unsafe { close(fd) };
}

/// wgpu enables the extension whenever it's there, so it's checked for itself too.
fn device_has_extension(device: &wgpu::Device) -> bool {
    let name = if cfg!(windows) { ash::khr::external_memory_win32::NAME } else { ash::khr::external_memory_fd::NAME };
    // SAFETY: only read.
    unsafe { device.as_hal::<Vulkan>() }.is_some_and(|d| d.enabled_device_extensions().contains(&name))
}
