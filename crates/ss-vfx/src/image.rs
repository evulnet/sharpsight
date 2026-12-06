//! Images as the SDK describes them (`NvCVImage`): either memory it allocated, or a view
//! of memory someone else owns (a decoded frame, a buffer the renderer shares).

use std::ffi::c_void;

use anyhow::Result;

use crate::ffi::{NvCvImage, colorspace, component, format, layout, memory};
use crate::{Sdk, check};

pub struct Image {
    /// Boxed: effects keep a pointer to it, so it mustn't move.
    pub(crate) raw: Box<NvCvImage>,
    sdk: &'static Sdk,
}

// SAFETY: the image's memory is the SDK's (or the owner's, who keeps it), not tied to a thread.
unsafe impl Send for Image {}

impl Image {
    /// RGBA, 8 bits a component, in CUDA memory the SDK allocates (opaque: alpha is 255).
    pub fn rgba(sdk: &'static Sdk, width: u32, height: u32) -> Result<Self> {
        let mut raw = NvCvImage::empty();
        // SAFETY: allocates into an empty image.
        let status = unsafe {
            (sdk.fns.image_alloc)(&mut raw, width, height, format::RGBA, component::U8, layout::CHUNKY, memory::GPU, 0)
        };
        let image = Self { raw: Box::new(raw), sdk };
        check(&sdk.fns, status, "allocating a frame in GPU memory")?;
        image.fill_opaque()?;
        Ok(image)
    }

    /// RGBA of `pixels`, in CUDA memory the SDK allocates (contents undefined).
    pub fn gpu(sdk: &'static Sdk, width: u32, height: u32, pixels: Pixels) -> Result<Self> {
        let mut raw = NvCvImage::empty();
        let (fmt, comp) = pixels.raw();
        // SAFETY: allocates into an empty image.
        let status =
            unsafe { (sdk.fns.image_alloc)(&mut raw, width, height, fmt, comp, layout::CHUNKY, memory::GPU, 0) };
        let image = Self { raw: Box::new(raw), sdk };
        check(&sdk.fns, status, "allocating a frame in GPU memory")?;
        Ok(image)
    }

    /// RGBA, 8 bits a component, in CPU memory the SDK allocates, rows tightly packed.
    pub fn rgba_cpu(sdk: &'static Sdk, width: u32, height: u32) -> Result<Self> {
        let mut raw = NvCvImage::empty();
        // SAFETY: allocates into an empty image.
        let status = unsafe {
            (sdk.fns.image_alloc)(&mut raw, width, height, format::RGBA, component::U8, layout::CHUNKY, memory::CPU, 1)
        };
        let image = Self { raw: Box::new(raw), sdk };
        check(&sdk.fns, status, "allocating a frame")?;
        Ok(image)
    }

    /// A view of NV12 in CUDA memory at `pointer`: `height` rows of luma `pitch` bytes
    /// apart, then the interleaved chroma rows.
    ///
    /// # Safety
    /// `pointer` must stay valid, and hold the whole picture, while the view is used.
    pub unsafe fn nv12_view(
        sdk: &'static Sdk,
        pointer: u64,
        width: u32,
        height: u32,
        pitch: u32,
        colour: Colour,
    ) -> Result<Self> {
        let mut raw = NvCvImage::empty();
        // SAFETY: describes memory the caller vouches for; nothing is allocated.
        let status = unsafe {
            (sdk.fns.image_init)(
                &mut raw,
                width,
                height,
                pitch as i32,
                pointer as *mut c_void,
                format::YUV420,
                component::U8,
                layout::NV12,
                memory::GPU,
            )
        };
        check(&sdk.fns, status, "describing a decoded frame")?;
        raw.colorspace = colour.bits();
        Ok(Self { raw: Box::new(raw), sdk })
    }

    /// A view of RGBA (8 bits a component) in CUDA memory at `pointer`, rows `pitch` bytes apart.
    ///
    /// # Safety
    /// `pointer` must stay valid, and hold `height` rows of `pitch` bytes, while the view is used.
    pub unsafe fn rgba_view(sdk: &'static Sdk, pointer: u64, width: u32, height: u32, pitch: u32) -> Result<Self> {
        // SAFETY: as the caller vouches.
        unsafe { Self::view(sdk, pointer, width, height, pitch, Pixels::Rgba8) }
    }

    /// A view of `pixels` in CUDA memory at `pointer`, rows `pitch` bytes apart.
    ///
    /// # Safety
    /// As for [`rgba_view`](Self::rgba_view), at `pixels`' size.
    pub unsafe fn view(
        sdk: &'static Sdk,
        pointer: u64,
        width: u32,
        height: u32,
        pitch: u32,
        pixels: Pixels,
    ) -> Result<Self> {
        let (fmt, comp) = pixels.raw();
        let mut raw = NvCvImage::empty();
        // SAFETY: describes memory the caller vouches for; nothing is allocated.
        let status = unsafe {
            (sdk.fns.image_init)(
                &mut raw,
                width,
                height,
                pitch as i32,
                pointer as *mut c_void,
                fmt,
                comp,
                layout::CHUNKY,
                memory::GPU,
            )
        };
        check(&sdk.fns, status, "describing a frame buffer")?;
        Ok(Self { raw: Box::new(raw), sdk })
    }

    /// What an effect loaded for this image depends on: size, layout and pixels (not
    /// where the pixels are).
    pub(crate) fn shape(&self) -> [u64; 4] {
        let r = &*self.raw;
        [
            u64::from(r.width) << 32 | u64::from(r.height),
            r.pitch as u32 as u64,
            (r.pixel_format as u32 as u64) << 32 | r.component_type as u32 as u64,
            u64::from(r.planar) << 8 | u64::from(r.gpu_mem),
        ]
    }

    /// Packed 10-bit RGB ([`Pixels::Rgb10A2`]).
    pub fn is_rgb10a2(&self) -> bool {
        self.raw.pixel_format == format::RGB10A2
    }

    pub fn width(&self) -> u32 {
        self.raw.width
    }

    pub fn height(&self) -> u32 {
        self.raw.height
    }

    /// Its device address (for one in CUDA memory).
    pub fn pointer(&self) -> u64 {
        self.raw.pixels as u64
    }

    pub fn pitch(&self) -> u32 {
        self.raw.pitch as u32
    }

    fn fill_opaque(&self) -> Result<()> {
        let bytes = self.raw.pitch as usize * self.raw.height as usize;
        // SAFETY: the image's own allocation, `pitch * height` bytes, not yet in use.
        unsafe { self.sdk.cuda.memset(self.pointer(), 0xff, bytes) }
    }

    /// Copies (and converts) `self` into `dst` on `stream`: NV12 to RGBA, GPU to CPU...
    pub fn transfer_to(&self, dst: &mut Image, stream: &sharpsight_cuda::Stream) -> Result<()> {
        // SAFETY: two valid images; the SDK allocates a temporary if it needs one.
        let status = unsafe {
            (self.sdk.fns.image_transfer)(&*self.raw, &mut *dst.raw, 1.0, stream.raw(), std::ptr::null_mut())
        };
        check(&self.sdk.fns, status, "converting a frame")
    }

    /// Its pixels, for one in CPU memory.
    pub fn bytes(&self) -> &[u8] {
        let len = self.raw.pitch as usize * self.raw.height as usize;
        if self.raw.gpu_mem as u32 != memory::CPU || self.raw.pixels.is_null() {
            return &[];
        }
        // SAFETY: a CPU image's `pitch * height` bytes, which it owns.
        unsafe { std::slice::from_raw_parts(self.raw.pixels as *const u8, len) }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: frees what the SDK allocated (nothing, for a view: it has no deletePtr).
        unsafe { (self.sdk.fns.image_dealloc)(&mut *self.raw) };
    }
}

/// Ways of storing RGBA pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pixels {
    Rgba8,
    Bgra8,
    /// 10 bits a colour, 2 of alpha, in 32.
    Rgb10A2,
    Rgba16,
    RgbaF16,
    RgbaF32,
}

impl Pixels {
    fn raw(self) -> (i32, i32) {
        match self {
            Pixels::Rgba8 => (format::RGBA, component::U8),
            Pixels::Bgra8 => (format::BGRA, component::U8),
            Pixels::Rgb10A2 => (format::RGB10A2, component::P32),
            Pixels::Rgba16 => (format::RGBA, component::U16),
            Pixels::RgbaF16 => (format::RGBA, component::F16),
            Pixels::RgbaF32 => (format::RGBA, component::F32),
        }
    }
}

/// How a YUV picture's numbers turn into colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Colour {
    pub matrix: Matrix,
    pub full_range: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    Bt601,
    Bt709,
    Bt2020,
}

impl Colour {
    fn bits(self) -> u8 {
        let m = match self.matrix {
            Matrix::Bt601 => colorspace::BT601,
            Matrix::Bt709 => colorspace::BT709,
            Matrix::Bt2020 => colorspace::BT2020,
        };
        m | if self.full_range { colorspace::FULL_RANGE } else { 0 } | colorspace::CHROMA_COSITED
    }
}
