//! No memory shared between CUDA and the display where the display isn't on Vulkan (macOS,
//! on Metal): frames come to the display through system memory instead.

use std::sync::Arc;

use anyhow::{Result, bail};
use sharpsight_cuda::DevicePtr;

/// Never made here: [`new`](Self::new) always says why not.
pub struct Sharer(());

/// Never made here.
pub struct SharedBuffer {
    pub buffer: wgpu::Buffer,
}

impl SharedBuffer {
    pub fn ptr(&self) -> DevicePtr {
        unreachable!("no shared buffers without Vulkan")
    }

    pub fn len(&self) -> usize {
        unreachable!("no shared buffers without Vulkan")
    }
}

impl Sharer {
    pub fn new(_device: &wgpu::Device) -> Result<Arc<Self>> {
        bail!("the display isn't on Vulkan here")
    }

    pub fn buffer(&self, _len: usize) -> Result<SharedBuffer> {
        bail!("the display isn't on Vulkan here")
    }
}
