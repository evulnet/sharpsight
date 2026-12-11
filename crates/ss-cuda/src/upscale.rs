//! Sharpsight's own 2x upscaler (`kernels/upscale.cu`): a trained network that, from the
//! luma of the frame and the two before it, adds to a bicubic upscale the detail it
//! misses, steady from frame to frame. It takes the converted picture (packed RGB) and
//! writes one twice the size. There are two networks: one working at half the video's
//! size, and a costlier one at its own size ([`Net`]).

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::deblur::Step;
use crate::kernels::{Function, Module, Packed, arg};
use crate::{Cuda, DeviceBuffer, DevicePtr, Stream};

/// Which of the upscaler's networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Net {
    /// Works at half the video's size: the usual one.
    Half,
    /// Works at the video's own size: more work, for more detail.
    Full,
}

impl Net {
    fn header(self) -> &'static str {
        match self {
            Net::Half => include_str!("../kernels/upscale_nn.h"),
            Net::Full => include_str!("../kernels/upscale_full_nn.h"),
        }
    }

    /// The kernels, built for compute 8.0 (m16n8k16 products) when `k16`.
    fn ptx(self, k16: bool) -> &'static str {
        match (self, k16) {
            (Net::Half, false) => include_str!("../kernels/upscale.ptx"),
            (Net::Half, true) => include_str!("../kernels/upscale_k16.ptx"),
            (Net::Full, false) => include_str!("../kernels/upscale_full.ptx"),
            (Net::Full, true) => include_str!("../kernels/upscale_full_k16.ptx"),
        }
    }

    /// A number the weights' header defines.
    fn defined(self, name: &str) -> usize {
        self.header()
            .lines()
            .find_map(|l| l.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok())
            .unwrap_or_else(|| panic!("{self:?}'s header defines {name}"))
    }

    /// How many of the video's samples, across and down, are one of the grid's.
    fn unshuffle(self) -> u32 {
        self.defined("UPSCALE_UNSHUFFLE") as u32
    }

    /// The grid the layers work on, for a `width` x `height` picture.
    fn grid(self, width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(self.unshuffle()), height.div_ceil(self.unshuffle()))
    }

    /// The last layer's channels (a grid sample's share of the picture twice the size,
    /// padded to 8).
    fn out_channels(self) -> usize {
        (2 * self.unshuffle() as usize).pow(2).max(8)
    }
}

#[repr(C)]
struct UpscaleArgs {
    src: u64,
    src_pitch: i32,
    width: i32,
    height: i32,
    format: i32,
    y0: u64,
    y1: u64,
    y2: u64,
    w2: i32,
    h2: i32,
    strength: f32,
    input: u64,
    f: u64,
    a: u64,
    b: u64,
    d: u64,
    out: u64,
    out_pitch: i32,
    vsr: u64,
    vsr_pitch: i32,
    mix: f32,
}

/// The memory a picture's size needs, for a network: the frames' luma (this one's and the
/// two before), and the layers' channels.
pub struct UpscaleBuffers {
    net: Net,
    width: u32,
    height: u32,
    history: [DeviceBuffer; 3],
    newest: usize,
    /// Frames in `history` that are this run's (0 to 3).
    held: usize,
    input: DeviceBuffer,
    f: DeviceBuffer,
    a: DeviceBuffer,
    b: DeviceBuffer,
    d: DeviceBuffer,
}

impl UpscaleBuffers {
    /// For `width` x `height` pictures (upscaled to twice that) with `net`.
    pub fn new(cuda: &'static Cuda, net: Net, width: u32, height: u32) -> Result<Self> {
        let (gw, gh) = net.grid(width, height);
        let grid = gw as usize * gh as usize;
        let luma = width as usize * height as usize * 2;
        let channels = grid * net.defined("UPSCALE_WIDTH") * 2;
        Ok(Self {
            net,
            width,
            height,
            history: [DeviceBuffer::new(cuda, luma)?, DeviceBuffer::new(cuda, luma)?, DeviceBuffer::new(cuda, luma)?],
            newest: 0,
            held: 0,
            input: DeviceBuffer::new(cuda, grid * 16 * 2)?,
            f: DeviceBuffer::new(cuda, channels)?,
            a: DeviceBuffer::new(cuda, channels)?,
            b: DeviceBuffer::new(cuda, channels)?,
            d: DeviceBuffer::new(cuda, grid * net.out_channels() * 4)?,
        })
    }

    /// Made for pictures this size, with this network.
    pub fn fits(&self, net: Net, width: u32, height: u32) -> bool {
        (self.net, self.width, self.height) == (net, width, height)
    }

    /// GPU memory in use.
    pub fn len(&self) -> usize {
        self.history.iter().map(DeviceBuffer::len).sum::<usize>()
            + self.input.len()
            + self.f.len()
            + self.a.len()
            + self.b.len()
            + self.d.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The frame `back` before the newest (0 is the newest), or the oldest there is.
    fn frame(&self, back: usize) -> DevicePtr {
        let back = back.min(self.held.max(1) - 1);
        self.history[(self.newest + 3 - back) % 3].ptr()
    }
}

pub struct Upscale {
    net: Net,
    luma: Function,
    pack: Function,
    first: Function,
    mids: Vec<Function>,
    last: Function,
    out: Function,
    _module: Module,
}

impl Upscale {
    pub fn get(cuda: &'static Cuda, net: Net) -> Result<&'static Upscale> {
        static U: [OnceLock<Result<Upscale, String>>; 2] = [OnceLock::new(), OnceLock::new()];
        U[net as usize]
            .get_or_init(|| Self::load(cuda, net).map_err(|e| format!("{e:#}")))
            .as_ref()
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda, net: Net) -> Result<Self> {
        let m = Module::load(cuda, net.ptx(cuda.k16()), "the upscaling kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self {
            net,
            luma: m.function("upscale_luma")?,
            pack: m.function("upscale_pack")?,
            first: m.function("upscale_first")?,
            mids: (0..net.defined("UPSCALE_MID_COUNT"))
                .map(|i| m.function(&format!("upscale_m{i}")))
                .collect::<Result<_>>()?,
            last: m.function("upscale_last")?,
            out: m.function("upscale_out")?,
            _module: m,
        })
    }

    /// `src` upscaled into `out` (twice its size, packed the same way), with `strength`
    /// (0 to 1) of the network's change on a bicubic upscale. With `blend`, VSR's upscale
    /// of `src` (as `out`) and how much of ours to mix into it (0 to 1). `bufs` keep this
    /// frame's luma for the two after.
    ///
    /// # Safety
    /// `src`, `out` and `blend`'s picture must be the sizes and packing given and stay valid
    /// until the stream's past this; `bufs` too.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply(
        &self,
        stream: &Stream,
        src: &Packed,
        out: &Packed,
        blend: Option<(&Packed, f32)>,
        bufs: &mut UpscaleBuffers,
        strength: f32,
        step: Step,
    ) -> Result<()> {
        anyhow::ensure!(bufs.fits(self.net, src.width, src.height), "the upscaler's buffers are for another size");
        anyhow::ensure!(
            (out.width, out.height) == (src.width * 2, src.height * 2) && out.ten_bit == src.ten_bit,
            "the upscaler writes a picture twice the size, packed the same way"
        );
        if let Some((v, _)) = blend {
            anyhow::ensure!(
                (v.width, v.height, v.ten_bit) == (out.width, out.height, out.ten_bit),
                "VSR's picture to blend with isn't the upscaler's size and packing"
            );
        }
        if step != Step::Same || bufs.held == 0 {
            if step == Step::Next && bufs.held > 0 {
                bufs.newest = (bufs.newest + 1) % 3;
                bufs.held = (bufs.held + 1).min(3);
            } else {
                bufs.held = 1;
            }
        }
        let (w, h) = (src.width, src.height);
        let (w2, h2) = self.net.grid(w, h);
        let mut a = UpscaleArgs {
            src: src.ptr,
            src_pitch: src.pitch as i32,
            width: w as i32,
            height: h as i32,
            format: i32::from(src.ten_bit),
            y0: bufs.frame(2),
            y1: bufs.frame(1),
            y2: bufs.frame(0),
            w2: w2 as i32,
            h2: h2 as i32,
            strength,
            input: bufs.input.ptr(),
            f: bufs.f.ptr(),
            a: bufs.a.ptr(),
            b: bufs.b.ptr(),
            d: bufs.d.ptr(),
            out: out.ptr,
            out_pitch: out.pitch as i32,
            vsr: blend.map_or(0, |(v, _)| v.ptr),
            vsr_pitch: blend.map_or(0, |(v, _)| v.pitch as i32),
            mix: blend.map_or(1.0, |(_, k)| k.clamp(0.0, 1.0)),
        };
        let mut args = [arg(&mut a)];
        let grid = (w2.div_ceil(16), h2.div_ceil(16));
        // SAFETY: the arguments match the kernels'; the caller vouches for its memory. The
        // luma, packing and output are a thread a pixel; the layers, on the tensor cores,
        // 128 threads a 16x16 block of the grid.
        unsafe {
            self.luma.launch_2d(stream, w, h, &mut args)?;
            self.pack.launch_2d(stream, w2, h2, &mut args)?;
            for l in std::iter::once(&self.first).chain(&self.mids).chain([&self.last]) {
                l.launch(stream, grid, (128, 1), &mut args)?;
            }
            self.out.launch_2d(stream, w * 2, h * 2, &mut args)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_match_the_kernel() {
        // 8 + 4 ints, 3 pointers, 2 ints and a float (then 4 bytes' padding), 6 pointers,
        // an int (and 4 bytes' padding), a pointer, an int and a float.
        assert_eq!(std::mem::size_of::<UpscaleArgs>(), 8 + 16 + 24 + 12 + 4 + 48 + 4 + 4 + 8 + 4 + 4);
    }

    #[test]
    fn headers_have_the_layers() {
        for net in [Net::Half, Net::Full] {
            assert!(net.defined("UPSCALE_WIDTH").is_multiple_of(8));
            assert!(net.defined("UPSCALE_MID_COUNT") > 0);
        }
        assert_eq!((Net::Half.unshuffle(), Net::Full.unshuffle()), (2, 1));
        assert_eq!((Net::Half.out_channels(), Net::Full.out_channels()), (16, 8));
    }
}
