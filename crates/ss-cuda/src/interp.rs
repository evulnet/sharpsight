//! Frame interpolation without a network (`kernels/interp.cu`): the frame at t between two
//! others, from the optical flow hardware's flow both ways (`oflow`), and the grey pictures
//! it's found on. The baseline the network (scripts/interp-train) has to beat.

use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};

use crate::kernels::{Function, Module, arg};
use crate::oflow::{Effort, FlowPlane, OpticalFlow};
use crate::{Copy2d, Cuda, DeviceBuffer, DevicePtr, Mem, Stream};

/// How a frame's pixels are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FramePixel {
    Rgba8 = 0,
    /// 10 bits each of R (the low bits), G and B, and 2 of alpha.
    Rgb10a2 = 1,
    /// Half floats.
    RgbaF16 = 2,
}

/// A frame in CUDA memory.
#[derive(Debug, Clone, Copy)]
pub struct FrameRef {
    pub ptr: DevicePtr,
    pub pitch: usize,
    pub width: u32,
    pub height: u32,
    pub pixel: FramePixel,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameArgs {
    ptr: u64,
    pitch: i32,
    w: i32,
    h: i32,
    pixel: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlowArgs {
    ptr: u64,
    pitch: i32,
    gw: i32,
    gh: i32,
    cell_x: f32,
    cell_y: f32,
    scale_x: f32,
    scale_y: f32,
}

#[repr(C)]
struct InterpArgs {
    a: FrameArgs,
    b: FrameArgs,
    out: FrameArgs,
    f01: FlowArgs,
    f10: FlowArgs,
    t: f32,
    sigma: f32,
}

#[repr(C)]
struct GreyArgs {
    src: FrameArgs,
    dst: u64,
    dst_pitch: i32,
    dw: i32,
    dh: i32,
}

impl From<FrameRef> for FrameArgs {
    fn from(f: FrameRef) -> Self {
        Self { ptr: f.ptr, pitch: f.pitch as i32, w: f.width as i32, h: f.height as i32, pixel: f.pixel as i32 }
    }
}

/// Pixels of disagreement between the flow and the flow back at which a frame's weight
/// falls to 1/e (interp.py's SIGMA).
pub const SIGMA: f32 = 1.5;

/// `flow` (on a picture of `seen` pixels) as the kernel takes it, for frames of `frame`.
fn flow_args(flow: FlowPlane, seen: (u32, u32), frame: (u32, u32)) -> FlowArgs {
    FlowArgs {
        ptr: flow.ptr,
        pitch: flow.pitch as i32,
        gw: flow.width as i32,
        gh: flow.height as i32,
        cell_x: frame.0 as f32 / flow.width as f32,
        cell_y: frame.1 as f32 / flow.height as f32,
        scale_x: frame.0 as f32 / seen.0 as f32,
        scale_y: frame.1 as f32 / seen.1 as f32,
    }
}

pub struct Interpolator {
    blend: Function,
    grey: Function,
    _module: Module,
}

impl Interpolator {
    pub fn get(cuda: &'static Cuda) -> Result<&'static Interpolator> {
        static S: OnceLock<Result<Interpolator, String>> = OnceLock::new();
        S.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/interp.ptx"), "the frame interpolation kernels")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self { blend: m.function("interp_blend")?, grey: m.function("grey_plane")?, _module: m })
    }

    /// Queues `frame`'s luma, area-averaged to `out`'s size, into `out` (a byte a pixel).
    ///
    /// # Safety
    /// Both must stay valid until the stream's past this.
    pub unsafe fn grey(&self, stream: &Stream, frame: FrameRef, out: FlowPlane) -> Result<()> {
        let mut a = GreyArgs {
            src: frame.into(),
            dst: out.ptr,
            dst_pitch: out.pitch as i32,
            dw: out.width as i32,
            dh: out.height as i32,
        };
        let mut args = [arg(&mut a)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.grey.launch_2d(stream, out.width, out.height, &mut args) }
    }

    /// Queues the frame at `t` between `a` (0) and `b` (1) into `out`, from the flow each
    /// way (`f01`: where each pixel of `a` is in `b`), found on grey pictures of `seen`.
    ///
    /// # Safety
    /// All must stay valid until the stream's past this.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn blend(
        &self,
        stream: &Stream,
        a: FrameRef,
        b: FrameRef,
        out: FrameRef,
        f01: FlowPlane,
        f10: FlowPlane,
        seen: (u32, u32),
        t: f32,
    ) -> Result<()> {
        let size = |f: &FrameRef| (f.width, f.height, f.pixel);
        ensure!(size(&a) == size(&out) && size(&b) == size(&out), "interpolation's frames are all one size and format");
        let frame = (out.width, out.height);
        let mut p = InterpArgs {
            a: a.into(),
            b: b.into(),
            out: out.into(),
            f01: flow_args(f01, seen, frame),
            f10: flow_args(f10, seen, frame),
            t: t.clamp(0.0, 1.0),
            sigma: SIGMA,
        };
        let mut args = [arg(&mut p)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.blend.launch_2d(stream, out.width, out.height, &mut args) }
    }
}

/// The largest grey picture the flow's found on: bigger frames are shrunk to fit (motion
/// is found as well on 1080p, and a 4K run costs four times as much).
pub const FLOW_MAX: (u32, u32) = (1920, 1088);

/// The size of the grey pictures the flow's found on, for frames of `frame`.
pub fn seen_size(frame: (u32, u32)) -> (u32, u32) {
    let s = (FLOW_MAX.0 as f32 / frame.0 as f32).min(FLOW_MAX.1 as f32 / frame.1 as f32).min(1.0);
    (((frame.0 as f32 * s).round() as u32).max(32), ((frame.1 as f32 * s).round() as u32).max(32))
}

/// Sharpsight's own frame generation for one frame size: the flow hardware's motion each
/// way between the last two frames, found once a pair, and frames at any t between them.
pub struct InBetween {
    of: OpticalFlow,
    interp: &'static Interpolator,
    f01: DeviceBuffer,
    f10: DeviceBuffer,
    flow_pitch: usize,
    seen: (u32, u32),
    /// Which flow input holds the newest frame's grey.
    newest: usize,
    /// Whether both inputs hold frames that follow on.
    pair: bool,
    /// Whether the pair's motion's been found.
    found: bool,
}

impl InBetween {
    /// For frames of `frame` pixels, the flow `grid` and `effort` as quality wants.
    pub fn new(cuda: &'static Cuda, stream: &Stream, frame: (u32, u32), grid: u32, effort: Effort) -> Result<Self> {
        let interp = Interpolator::get(cuda)?;
        let seen = seen_size(frame);
        let of = OpticalFlow::new(cuda, stream, seen.0, seen.1, grid, effort, false)
            .with_context(|| format!("starting the optical flow hardware at {}x{}", seen.0, seen.1))?;
        let f = of.flow();
        let (f01, flow_pitch) = DeviceBuffer::rows(cuda, f.width as usize * 4, f.height as usize)?;
        let (f10, _) = DeviceBuffer::rows(cuda, f.width as usize * 4, f.height as usize)?;
        Ok(Self { of, interp, f01, f10, flow_pitch, seen, newest: 1, pair: false, found: false })
    }

    fn plane(&self, buf: &DeviceBuffer) -> FlowPlane {
        let f = self.of.flow();
        FlowPlane { ptr: buf.ptr(), pitch: self.flow_pitch, width: f.width, height: f.height }
    }

    /// Takes the next frame (the one after the last given; `follows` if it follows on from
    /// it, not after a seek or a cut): its grey, for the motion to and from the one before,
    /// found when a frame between them is first wanted. Queued on `stream`, the session's.
    ///
    /// # Safety
    /// `frame` must stay valid until the stream's past this.
    pub unsafe fn push(&mut self, stream: &Stream, frame: FrameRef, follows: bool) -> Result<()> {
        let next = 1 - self.newest;
        // SAFETY: the caller vouches for the frame; the input's ours.
        unsafe { self.interp.grey(stream, frame, self.of.input(next))? };
        self.newest = next;
        self.pair = follows;
        self.found = false;
        Ok(())
    }

    /// Whether there's a pair to make frames between.
    pub fn ready(&self) -> bool {
        self.pair
    }

    fn find_motion(&mut self, stream: &Stream) -> Result<()> {
        let (before, next) = (1 - self.newest, self.newest);
        let f = self.of.flow();
        for (from, to, dst) in [(before, next, self.f01.ptr()), (next, before, self.f10.ptr())] {
            self.of.run(from, to, false)?;
            let copy = Copy2d {
                src: Mem::Device { ptr: f.ptr, pitch: f.pitch },
                dst: Mem::Device { ptr: dst, pitch: self.flow_pitch },
                row_bytes: f.width as usize * 4,
                rows: f.height as usize,
            };
            // SAFETY: both hold the flow's rows; queued after the run, before the next.
            unsafe { copy.enqueue(stream)? };
        }
        self.found = true;
        Ok(())
    }

    /// Queues the frame at `t` between the last two pushed, `a` (the earlier) and `b`, into
    /// `out` (the motion first, if this pair's not had it found).
    ///
    /// # Safety
    /// All must stay valid until the stream's past this; `a` and `b` must hold what was
    /// pushed.
    pub unsafe fn at(&mut self, stream: &Stream, a: FrameRef, b: FrameRef, out: FrameRef, t: f32) -> Result<()> {
        ensure!(self.pair, "no pair of frames to make one between");
        if !self.found {
            self.find_motion(stream)?;
        }
        let (f01, f10) = (self.plane(&self.f01), self.plane(&self.f10));
        // SAFETY: as the caller vouches; the flows are ours.
        unsafe { self.interp.blend(stream, a, b, out, f01, f10, self.seen, t) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn args_match_the_kernel() {
        assert_eq!(size_of::<FrameArgs>(), 24);
        assert_eq!(size_of::<FlowArgs>(), 40);
        assert_eq!(size_of::<InterpArgs>(), 3 * 24 + 2 * 40 + 8);
        assert_eq!(size_of::<GreyArgs>(), 48);
    }

    #[test]
    fn flow_cells_and_scale_follow_the_sizes() {
        let f = FlowPlane { ptr: 0, pitch: 4 * 480, width: 480, height: 270 };
        // Flow found on 1080p grey at grid 4, for 4K frames.
        let a = flow_args(f, (1920, 1080), (3840, 2160));
        assert_eq!((a.cell_x, a.cell_y, a.scale_x, a.scale_y), (8.0, 8.0, 2.0, 2.0));
    }

    #[test]
    fn flow_is_found_on_1080p_at_most() {
        assert_eq!(seen_size((1920, 800)), (1920, 800));
        assert_eq!(seen_size((3840, 2160)), (1920, 1080));
        assert_eq!(seen_size((1280, 720)), (1280, 720));
        assert_eq!(seen_size((4096, 1716)), (1920, 804));
    }
}
