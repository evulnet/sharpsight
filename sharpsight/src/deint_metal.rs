//! The field stage's GPU work on macOS, on Metal (`sharpsight-metal`'s port of the
//! deinterlacing kernels): what `deint.rs` does on CUDA elsewhere. Pictures are decoded on
//! the CPU here, and our buffers are in the memory the CPU and GPU share, so copies in (and
//! weaving, which is copying rows) are the CPU's; each lot of GPU work is waited for before
//! anything's returned, so nothing's in flight between calls.

use std::sync::Arc;

use anyhow::{Result, bail};
use sharpsight_metal::deint::{Deint, Motion};
use sharpsight_metal::{Buffer, Metal};

use super::{
    COMB_BYTES, COMB_THRESHOLD, DIFF_BYTES, Fields, FrameBuf, METRICS, Parity, Picture, Planes, edge_step,
    field_offset, field_shape, learned,
};
use crate::source::Layout;

/// What stands for CUDA's stream: Metal's work is waited for where it's sent, so there's
/// never anything to wait for.
pub struct Stream;

impl Stream {
    pub fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// Metal's things for the field stage.
pub struct Gpu {
    metal: &'static Metal,
    kernels: &'static Deint,
    /// The measurements (METRICS bytes).
    metrics: Buffer,
    /// Block motion, for motion compensation.
    motion: Option<Buffer>,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        let metal = Metal::get()?;
        Ok(Self { metal, kernels: Deint::get()?, metrics: metal.buffer(METRICS)?, motion: None })
    }

    pub fn metal(&self) -> &'static Metal {
        self.metal
    }
}

impl FrameBuf {
    pub(super) fn new(metal: &Metal, layout: Layout) -> Result<Self> {
        // Rows packed.
        let planes =
            layout.plane_sizes().iter().map(|&(rb, rows)| Ok((metal.buffer(rb * rows)?, rb))).collect::<Result<_>>()?;
        Ok(Self { layout, planes })
    }

    /// The planes' GPU addresses.
    pub fn ptrs(&self) -> Vec<u64> {
        self.planes.iter().map(|(b, _)| b.address()).collect()
    }

    /// The planes' buffers (for a dispatch's uses).
    pub fn buffers(&self) -> Vec<&Buffer> {
        self.planes.iter().map(|(b, _)| b).collect()
    }

    /// Copies `rows` rows of `rb` bytes, from `src` (`src_pitch` apart) to plane `i`'s rows
    /// from `first`, every `every`th.
    ///
    /// # Safety
    /// `src` must hold that many rows; nobody else may be using this buffer's plane meanwhile
    /// (it's held only by its maker and the pool, and the GPU's not working on it).
    #[allow(clippy::too_many_arguments)]
    unsafe fn write_rows(
        &self,
        i: usize,
        first: usize,
        every: usize,
        src: *const u8,
        src_pitch: usize,
        rb: usize,
        rows: usize,
    ) {
        let (buf, pitch) = &self.planes[i];
        assert!(rows == 0 || (first + (rows - 1) * every) * pitch + rb <= buf.len(), "rows outside the plane");
        // SAFETY: inside the buffer (checked) and the source (as the caller vouches); the
        // caller vouches nothing else is touching the buffer.
        unsafe {
            let dst = buf.contents();
            for r in 0..rows {
                std::ptr::copy_nonoverlapping(src.add(r * src_pitch), dst.add((first + r * every) * pitch), rb);
            }
        }
    }
}

/// Plane `i` of `b`, rows packed, into `out`.
pub fn read_plane(b: &FrameBuf, i: usize, out: &mut [u8]) {
    let (rb, rows) = b.layout.plane_sizes()[i];
    let (buf, pitch) = &b.planes[i];
    for r in 0..rows {
        out[r * rb..][..rb].copy_from_slice(&buf.bytes()[r * pitch..][..rb]);
    }
}

/// There's no CUDA memory on a Mac.
pub fn read_device(_ptr: u64, _pitch: usize, _rb: usize, _rows: usize, _bytes: &mut [u8]) -> Result<()> {
    bail!("a picture in CUDA memory, on a Mac")
}

impl Fields {
    pub(super) fn copy_in(&mut self, pic: &Picture, _stream: &Stream) -> Result<Arc<FrameBuf>> {
        let Planes::Host { ptrs, pitches } = &pic.planes else { bail!("a picture in CUDA memory, on a Mac") };
        let buf = self.buffer(pic.layout)?;
        for (i, &(rb, rows)) in pic.layout.plane_sizes().iter().enumerate() {
            // SAFETY: the decoder's plane has `rows` rows of at least `rb` bytes, `pitch`
            // apart, while `pic` lives; `buf` is the pool's and ours only, and idle.
            unsafe { buf.write_rows(i, 0, 1, ptrs[i], pitches[i], rb, rows) };
        }
        Ok(buf)
    }

    /// As on CUDA: history[cur]'s luma (`cb`) measured against its neighbours' (`pb`, `nb`).
    pub(super) fn measure(
        &mut self,
        pb: &FrameBuf,
        cb: &FrameBuf,
        nb: &FrameBuf,
        keep: Parity,
        _stream: &Stream,
    ) -> Result<Vec<u32>> {
        let g = &mut self.gpu;
        let luma = cb.shapes()[0];
        let (lp, lc, ln) = (&pb.planes[0].0, &cb.planes[0].0, &nb.planes[0].0);
        // Woven: the kept field from this picture, the other from each candidate.
        let weave = |other| if keep == Parity::Top { (lc, other) } else { (other, lc) };
        g.metrics.bytes_mut().fill(0);
        let m = &g.metrics;
        let field = field_shape(luma, keep);
        let off = field_offset(luma, keep) as usize;
        let other = field_shape(luma, keep.other());
        let o = field_offset(luma, keep.other()) as usize;
        let diffs = 3 * COMB_BYTES;
        let mut batch = g.metal.batch()?;
        for (i, other) in [lc, lp, ln].into_iter().enumerate() {
            let (t, b) = weave(other);
            g.kernels.comb(&mut batch, luma, t, b, COMB_THRESHOLD, m, i * COMB_BYTES);
        }
        g.kernels.frame_diff(&mut batch, field, lc, lp, off, m, diffs);
        g.kernels.frame_diff(&mut batch, other, lc, lp, o, m, diffs + DIFF_BYTES);
        g.kernels.frame_diff(&mut batch, other, lc, ln, o, m, diffs + 2 * DIFF_BYTES);
        batch.finish()?;
        Ok(m.bytes()[..METRICS].as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect())
    }

    /// As on CUDA: `cur`'s `keep` field made a whole frame, into a new buffer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn deinterlace(
        &mut self,
        prev: &FrameBuf,
        cur: &FrameBuf,
        next: &FrameBuf,
        keep: Parity,
        first: bool,
        mc: bool,
        _stream: &Stream,
    ) -> Result<Arc<FrameBuf>> {
        let out = self.buffer(cur.layout)?;
        let g = &mut self.gpu;
        let shapes = cur.shapes();
        // Luma's moved along its motion; chroma's filled in as it is.
        let (stride, bytes) = Motion::size(shapes[0].width, shapes[0].height);
        if mc && g.motion.as_ref().is_none_or(|m| m.len() < bytes) {
            g.motion = Some(g.metal.buffer(bytes)?);
        }
        let mut batch = g.metal.batch()?;
        for (i, shape) in shapes.into_iter().enumerate() {
            let motion = match &g.motion {
                Some(buffer) if mc && i == 0 => Some(Motion { buffer, stride }),
                _ => None,
            };
            let (p, c, n, o) = (&prev.planes[i].0, &cur.planes[i].0, &next.planes[i].0, &out.planes[i].0);
            if let Some(m) = motion {
                g.kernels.mc_search(&mut batch, shape, p, c, n, keep, first, m);
            }
            g.kernels.bwdif(&mut batch, shape, p, c, n, o, keep, first, motion, edge_step(&cur.layout, i), learned(i));
        }
        batch.finish()?;
        Ok(out)
    }

    /// As on CUDA: `cur`'s `keep` field woven with `other`'s other field, into a new buffer.
    pub(super) fn weave(
        &mut self,
        cur: &FrameBuf,
        other: &FrameBuf,
        keep: Parity,
        _stream: &Stream,
    ) -> Result<Arc<FrameBuf>> {
        let out = self.buffer(cur.layout)?;
        for (i, shape) in cur.shapes().into_iter().enumerate() {
            for (parity, from) in [(keep, cur), (keep.other(), other)] {
                let first = field_offset(shape, parity) as usize / shape.pitch;
                let rows = field_shape(shape, parity).height as usize;
                let (src, pitch) = &from.planes[i];
                let rb = (shape.width * shape.bytes) as usize;
                // SAFETY: rows of our buffers, all of this layout (so the source holds them);
                // `out` is the pool's and ours only, and nothing's on the GPU.
                unsafe { out.write_rows(i, first, 2, src.bytes()[first * pitch..].as_ptr(), 2 * pitch, rb, rows) };
            }
        }
        Ok(out)
    }
}
