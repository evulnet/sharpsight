//! Deinterlacing and inverse telecine, between decoding and conversion.
//!
//! Interlaced pictures are copied into a short history on the GPU (so the decoder's
//! surfaces go back at once). Each picture is measured against its neighbours: how combed
//! it is as it stands, and woven with the previous or next picture's other field, and how
//! much its kept field differs from the last picture's. From those, section by section:
//!
//! - **film** (3:2 pulldown, as on NTSC DVDs): fields are matched back into the film's
//!   frames, the repeated frame in each five dropped, and the four left timed evenly, so
//!   23.976 fps film plays as it was shot, with nothing interpolated;
//! - **video** (shot interlaced): each field becomes a frame (motion adaptive, as bwdif),
//!   at the field rate (50 or 59.94 a second);
//! - **progressive** (film in an interlaced stream at 25 fps, say): pictures go on as they
//!   are.
//!
//! Switching needs the evidence to hold for a while, so a still scene, or a moment of
//! little motion, doesn't flip it.

use std::collections::VecDeque;
use std::sync::Arc;

use anyhow::Result;
#[cfg(not(target_os = "macos"))]
use sharpsight_cuda::deint::{COMB_BYTES, DIFF_BYTES, Deint, Motion, Parity, Shape};
#[cfg(not(target_os = "macos"))]
use sharpsight_cuda::{Copy2d, Cuda, DeviceBuffer, Mem, PinnedBuffer, Stream};
#[cfg(target_os = "macos")]
use sharpsight_metal::deint::{COMB_BYTES, DIFF_BYTES, Parity, Shape};

// On macOS the GPU work's on Metal: the same kernels, ported, and buffers in the memory the
// CPU and GPU share (pictures are decoded on the CPU there).
#[cfg(target_os = "macos")]
#[path = "deint_metal.rs"]
mod metal;
#[cfg(target_os = "macos")]
use metal::{Stream, read_device};

use crate::settings::{DeintMode, Deinterlace};
use crate::source::{Layout, Picture, Planes};

/// Samples differing from the rows either side by more than this (8-bit) can be combing.
const COMB_THRESHOLD: u32 = 9;
/// Frames of evidence looked back over.
const WINDOW: usize = 20;
/// Frames without combing, of the 20, to take a section as progressive...
const PROGRESSIVE_CLEAN: usize = 12;
/// ...and frames since the last combed one.
const PROGRESSIVE_SINCE_COMBED: u32 = 60;
/// Where pictures are flagged progressive (and only watched for combing), the frames of
/// the 20 that must be combed to take it as video, or matched, as film: more than where
/// they're flagged interlaced, as the flags are some evidence.
const WATCHED_COMBED: usize = 10;
const WATCHED_MATCHED: usize = 6;
/// Pictures flagged progressive are watched for combing up to this tall (interlaced
/// video's no taller than 1080 lines).
const WATCHED_HEIGHT: u32 = 1088;
/// ...and up to this frame rate: interlaced video stored as progressive frames is 25 or
/// 29.97 of them a second. Faster, the pictures are too close in time for weaving with a
/// neighbour to comb much more than weaving as they are, so detail passes for combing.
const WATCHED_FPS: f64 = 31.0;
/// Watched, a picture's taken as combed only where woven with a neighbour's field it combs
/// less than this many times as much as woven as it is (shot interlaced, about as much;
/// progressive detail that moves a little, 1.3 times as much and more).
const WATCHED_RATIO: f64 = 1.3;

/// A picture's planes in GPU memory of ours, laid out as `layout` says.
pub struct FrameBuf {
    layout: Layout,
    #[cfg(not(target_os = "macos"))]
    planes: Vec<(DeviceBuffer, usize)>,
    #[cfg(target_os = "macos")]
    planes: Vec<(sharpsight_metal::Buffer, usize)>,
}

#[cfg(not(target_os = "macos"))]
impl FrameBuf {
    fn new(cuda: &'static Cuda, layout: Layout) -> Result<Self> {
        let planes =
            layout.plane_sizes().iter().map(|&(rb, rows)| DeviceBuffer::rows(cuda, rb, rows)).collect::<Result<_>>()?;
        Ok(Self { layout, planes })
    }

    pub fn ptrs(&self) -> Vec<u64> {
        self.planes.iter().map(|(b, _)| b.ptr()).collect()
    }
}

impl FrameBuf {
    pub fn pitches(&self) -> Vec<usize> {
        self.planes.iter().map(|(_, p)| *p).collect()
    }

    /// Each plane's shape, for the kernels.
    fn shapes(&self) -> Vec<Shape> {
        self.layout
            .plane_sizes()
            .iter()
            .zip(&self.planes)
            .map(|(&(rb, rows), (_, pitch))| Shape {
                width: (rb / self.layout.bytes as usize) as u32,
                height: rows as u32,
                bytes: self.layout.bytes,
                pitch: *pitch,
            })
            .collect()
    }
}

/// Where a frame to convert is.
pub enum Src {
    /// As decoded.
    Picture(Picture),
    /// Made here (shared with the history while it's needed there).
    Gpu(Arc<FrameBuf>),
}

/// A frame for the conversion.
pub struct Frame {
    pub pts: f64,
    pub layout: Layout,
    pub src: Src,
    /// GPU time spent here on it, ms.
    pub deint_ms: Option<f32>,
    /// What was done, for the panel.
    pub note: Option<Arc<str>>,
    /// Frames a second made, where that's not the video's.
    pub rate: Option<f64>,
}

impl Frame {
    pub fn picture(p: Picture) -> Self {
        Self { pts: p.pts, layout: p.layout, src: Src::Picture(p), deint_ms: None, note: None, rate: None }
    }

    /// Another handle on a frame in memory of ours (None for the decoder's).
    pub fn shared(&self) -> Option<Frame> {
        let Src::Gpu(b) = &self.src else { return None };
        Some(Frame {
            pts: self.pts,
            layout: self.layout,
            src: Src::Gpu(b.clone()),
            deint_ms: None,
            note: self.note.clone(),
            rate: self.rate,
        })
    }

    pub fn bytes(&self) -> usize {
        self.layout.plane_sizes().iter().map(|(rb, rows)| rb * rows).sum()
    }
}

/// What a section is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Progressive,
    Video,
    Film,
}

/// What one picture looked like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    /// Combed however it's woven: shot interlaced, and moving.
    Combed,
    /// Combed as it is, clean woven with a neighbour's field: pulldown.
    Matched,
    /// Clean as it is, and moving.
    Clean,
    /// Clean, and nothing moved: says nothing.
    Still,
}

/// How a picture's other field is best taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Match {
    Current,
    Previous,
    Next,
}

struct Input {
    buf: Arc<FrameBuf>,
    pts: f64,
    tff: bool,
}

struct Matched {
    buf: Arc<FrameBuf>,
    pts: f64,
    /// How much it differs from the last matched frame.
    diff: u64,
}

pub struct Fields {
    #[cfg(not(target_os = "macos"))]
    cuda: &'static Cuda,
    #[cfg(not(target_os = "macos"))]
    kernels: &'static Deint,
    #[cfg(target_os = "macos")]
    gpu: metal::Gpu,
    stream: Arc<Stream>,
    pool: Vec<Arc<FrameBuf>>,
    history: VecDeque<Input>,
    /// The first picture since a reset has been handled.
    started: bool,
    mode: Mode,
    evidence: VecDeque<Class>,
    since_combed: u32,
    /// Film: matched frames waiting for their cycle of five to be decimated.
    cycle: Vec<Matched>,
    /// Seconds a picture, as seen.
    duration: f64,
    #[cfg(not(target_os = "macos"))]
    metrics: DeviceBuffer,
    /// Block motion, for motion compensation.
    #[cfg(not(target_os = "macos"))]
    motion: Option<DeviceBuffer>,
    #[cfg(not(target_os = "macos"))]
    metrics_host: PinnedBuffer,
    /// The stream's had interlaced pictures.
    interlaced_seen: bool,
    /// Pictures are flagged progressive, and only watched for combing.
    watching: bool,
    /// The mode's been set for the stream.
    initialised: bool,
    /// How combed pictures that aren't look (combed samples: fine detail and noise count),
    /// from the clean ones lately.
    floor: Option<f64>,
    note: Option<Arc<str>>,
    /// Video's made at the field rate (as last set).
    field_rate: bool,
    noted: Option<(Mode, bool, bool, bool)>,
}

/// Three weaves' combing, then the kept field's difference from the previous picture's,
/// and the other field's from the previous and next pictures'.
const METRICS: usize = 3 * COMB_BYTES + 3 * DIFF_BYTES;

impl Fields {
    pub fn new(#[cfg(not(target_os = "macos"))] cuda: &'static Cuda) -> Result<Self> {
        #[cfg(not(target_os = "macos"))]
        cuda.enter()?;
        Ok(Self {
            #[cfg(not(target_os = "macos"))]
            cuda,
            #[cfg(not(target_os = "macos"))]
            kernels: Deint::get(cuda)?,
            #[cfg(target_os = "macos")]
            gpu: metal::Gpu::new()?,
            #[cfg(not(target_os = "macos"))]
            stream: Arc::new(Stream::new(cuda)?),
            #[cfg(target_os = "macos")]
            stream: Arc::new(Stream),
            pool: Vec::new(),
            history: VecDeque::new(),
            started: false,
            mode: Mode::Video,
            evidence: VecDeque::new(),
            since_combed: PROGRESSIVE_SINCE_COMBED,
            cycle: Vec::new(),
            duration: 0.0,
            #[cfg(not(target_os = "macos"))]
            metrics: DeviceBuffer::new(cuda, METRICS)?,
            #[cfg(not(target_os = "macos"))]
            motion: None,
            #[cfg(not(target_os = "macos"))]
            metrics_host: PinnedBuffer::new(cuda, METRICS)?,
            interlaced_seen: false,
            watching: false,
            initialised: false,
            floor: None,
            note: None,
            field_rate: true,
            noted: None,
        })
    }

    /// After a seek: nothing before it is wanted.
    pub fn reset(&mut self) {
        self.history.clear();
        self.cycle.clear();
        self.evidence.clear();
        self.started = false;
        self.since_combed = PROGRESSIVE_SINCE_COMBED;
    }

    /// The pictures to convert for `pic` (none yet, one, or more).
    pub fn push(&mut self, pic: Picture, s: &Deinterlace, fps: f64) -> Result<Vec<Frame>> {
        #[cfg(not(target_os = "macos"))]
        self.cuda.enter()?;
        let stream = &self.stream.clone();
        let fields = match s.mode {
            DeintMode::Off => false,
            DeintMode::Always => true,
            DeintMode::Auto => {
                self.interlaced_seen |= pic.interlaced;
                self.interlaced_seen || (s.detect_combing && pic.layout.height <= WATCHED_HEIGHT && fps <= WATCHED_FPS)
            }
        };
        self.watching = s.mode == DeintMode::Auto && !self.interlaced_seen;
        if !self.initialised && fields {
            self.initialised = true;
            self.mode = if self.watching { Mode::Progressive } else { Mode::Video };
        }
        if !fields {
            // Leaving the field stage: what's held goes first.
            let mut out = self.flush_on(stream)?;
            out.push(Frame::picture(pic));
            return Ok(out);
        }
        if self.history.back().is_some_and(|h| h.buf.layout != pic.layout) {
            let mut out = self.flush_on(stream)?;
            out.extend(self.take(pic, s, fps, stream)?);
            return Ok(out);
        }
        self.take(pic, s, fps, stream)
    }

    /// The pictures still held, at the end of the file.
    pub fn flush(&mut self) -> Result<Vec<Frame>> {
        let stream = &self.stream.clone();
        self.flush_on(stream)
    }

    fn flush_on(&mut self, stream: &Stream) -> Result<Vec<Frame>> {
        let mut out = Vec::new();
        if let Some(last) = self.history.len().checked_sub(1) {
            let s = Deinterlace::default();
            if !self.started {
                out.extend(self.handle(0, 0, 0, &s, stream)?);
            } else if last >= 1 {
                out.extend(self.handle(last - 1, last, last, &s, stream)?);
            }
        }
        out.extend(self.release_cycle(false));
        self.history.clear();
        self.started = false;
        Ok(out)
    }

    fn take(&mut self, pic: Picture, s: &Deinterlace, fps: f64, stream: &Stream) -> Result<Vec<Frame>> {
        let buf = self.copy_in(&pic, stream)?;
        if let Some(h) = self.history.back() {
            let d = pic.pts - h.pts;
            if d > 0.0 && d < 0.25 {
                self.duration = if self.duration > 0.0 { self.duration * 0.9 + d * 0.1 } else { d };
            }
        }
        if self.duration <= 0.0 && fps > 0.0 {
            self.duration = 1.0 / fps;
        }
        // Pictures flagged progressive say nothing of field order: top first is the more usual.
        let tff = if pic.interlaced { pic.top_field_first } else { true };
        self.history.push_back(Input { buf, pts: pic.pts, tff });
        drop(pic);
        let mut out = Vec::new();
        if !self.started && self.history.len() >= 2 {
            self.started = true;
            out.extend(self.handle(0, 0, 1, s, stream)?);
        }
        if self.history.len() >= 3 {
            out.extend(self.handle(0, 1, 2, s, stream)?);
            self.history.pop_front();
        }
        Ok(out)
    }

    /// `frame` in memory of ours (a copy if it's still the decoder's), to keep: for the
    /// frames stepped back through.
    pub fn keep(&mut self, frame: &Frame) -> Result<Frame> {
        let buf = match &frame.src {
            Src::Gpu(b) => b.clone(),
            Src::Picture(pic) => {
                #[cfg(not(target_os = "macos"))]
                self.cuda.enter()?;
                let stream = self.stream.clone();
                let buf = self.copy_in(pic, &stream)?;
                stream.sync()?;
                buf
            }
        };
        Ok(Frame {
            pts: frame.pts,
            layout: frame.layout,
            src: Src::Gpu(buf),
            deint_ms: None,
            note: frame.note.clone(),
            rate: frame.rate,
        })
    }

    /// A buffer for `layout`, unused elsewhere.
    fn buffer(&mut self, layout: Layout) -> Result<Arc<FrameBuf>> {
        self.pool.retain(|b| b.layout == layout || Arc::strong_count(b) > 1);
        if let Some(b) = self.pool.iter().find(|b| Arc::strong_count(b) == 1) {
            return Ok(b.clone());
        }
        #[cfg(not(target_os = "macos"))]
        let b = Arc::new(FrameBuf::new(self.cuda, layout)?);
        #[cfg(target_os = "macos")]
        let b = Arc::new(FrameBuf::new(self.gpu.metal(), layout)?);
        self.pool.push(b.clone());
        Ok(b)
    }

    #[cfg(not(target_os = "macos"))]
    fn copy_in(&mut self, pic: &Picture, stream: &Stream) -> Result<Arc<FrameBuf>> {
        let buf = self.buffer(pic.layout)?;
        let sizes = pic.layout.plane_sizes();
        for (i, (&(rb, rows), (dst, pitch))) in sizes.iter().zip(&buf.planes).enumerate() {
            let src = match &pic.planes {
                Planes::Cuda { ptrs, pitches } => Mem::Device { ptr: ptrs[i], pitch: pitches[i] },
                Planes::Host { ptrs, pitches } => Mem::Host { ptr: ptrs[i].cast(), pitch: pitches[i] },
            };
            let copy = Copy2d { src, dst: dst.mem(*pitch), row_bytes: rb, rows };
            // SAFETY: the picture's plane (alive till the stream's synced, which handling
            // does before it's dropped) into our buffer, which nobody else holds.
            unsafe { copy.enqueue(stream)? };
        }
        // The picture's memory goes back to the decoder once this returns.
        stream.sync()?;
        Ok(buf)
    }

    #[cfg(not(target_os = "macos"))]
    fn read_metrics(&mut self, stream: &Stream, bytes: usize) -> Result<Vec<u32>> {
        let copy =
            Copy2d { src: self.metrics.mem(bytes), dst: self.metrics_host.mem(bytes), row_bytes: bytes, rows: 1 };
        // SAFETY: our buffers, big enough.
        unsafe { copy.enqueue(stream)? };
        stream.sync()?;
        let b = &self.metrics_host.bytes()[..bytes];
        Ok(b.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect())
    }

    /// Measures history[cur] against history[prev] and history[next], decides, and makes
    /// what's to be shown for it.
    fn handle(&mut self, prev: usize, cur: usize, next: usize, s: &Deinterlace, stream: &Stream) -> Result<Vec<Frame>> {
        let started = std::time::Instant::now();
        let (p, c, n) = (&self.history[prev], &self.history[cur], &self.history[next]);
        let (pb, cb, nb) = (p.buf.clone(), c.buf.clone(), n.buf.clone());
        let (pts, tff) = (c.pts, c.tff);
        let keep = if tff { Parity::Top } else { Parity::Bottom };
        let luma = cb.shapes()[0];
        let field = field_shape(luma, keep);
        let w = self.measure(&pb, &cb, &nb, keep, stream)?;
        // Combed samples in all: the most combed block's count is thrown by noise and fine
        // detail, which comb however they're woven.
        let (tc, tp, tn) = (f64::from(w[1]), f64::from(w[3]), f64::from(w[5]));
        let total = |i: usize| u64::from(w[i]) | (u64::from(w[i + 1]) << 32);
        let (diff, other_p, other_n) = (total(8), total(12), total(16));
        // The other field repeated from a neighbour (3:2 pulldown repeats one in five):
        // weaving with it is weaving as it is. Repeated, it differs by compression noise;
        // moved on, by far more than the kept field does... or the kept field's the same.
        let repeat = |d: u64| (d as f64) < 0.25 * (diff as f64).max(f64::from(field.width * field.height) * 0.5);
        // A neighbour not there (the first or last picture) can't be matched.
        let tp = if prev == cur { f64::INFINITY } else { tp };
        let tn = if next == cur { f64::INFINITY } else { tn };
        // A neighbour's field only where it's clearly better (as good, it's likely the same).
        let (best, best_comb) = [(Match::Previous, tp), (Match::Next, tn)]
            .into_iter()
            .filter(|&(_, t)| t < 0.9 * tc)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((Match::Current, tc));
        let (rep_p, rep_n) = (prev != cur && repeat(other_p), next != cur && repeat(other_n));
        let class = classify(tc, tp, tn, rep_p, rep_n, f64::from(luma.width) * f64::from(luma.height));
        let class = if self.watching { watched(class, tc, tp, tn) } else { class };
        log::trace!("fields: combed {tc} woven, {tp} with the previous, {tn} with the next: {class:?}");
        if class == Class::Clean {
            self.floor = Some(self.floor.map_or(tc, |f| f * 0.7 + tc * 0.3));
        }
        // Matched, but still combed (an orphaned field, at an edit): made whole instead.
        let still_combed =
            self.floor.is_some_and(|f| best_comb > 2.0 * f + 0.002 * f64::from(luma.width * luma.height));
        self.decide(class, s);
        log::trace!(
            "fields {pts:.3}: comb c {tc} p {tp} n {tn} floor {:?} diff {diff} other {other_p} {other_n} -> {class:?} {best:?}, {:?}",
            self.floor.map(|f| f.round()),
            self.mode
        );
        let mut out = Vec::new();
        let dur = if self.duration > 0.0 { self.duration } else { 1.0 / 30.0 };
        match self.mode {
            Mode::Progressive => {
                out.extend(self.release_cycle(false));
                out.push(self.frame(cb.clone(), pts));
            }
            // A picture whose fields go together (progressive, inside interlaced video): as it is.
            Mode::Video if class == Class::Clean && s.mode == DeintMode::Auto => {
                out.extend(self.release_cycle(false));
                out.push(self.frame(cb.clone(), pts));
            }
            Mode::Video => {
                out.extend(self.release_cycle(false));
                let a = self.deinterlace(&pb, &cb, &nb, keep, true, s.motion, stream)?;
                out.push(self.frame(a, pts));
                if s.field_rate {
                    let b = self.deinterlace(&pb, &cb, &nb, keep.other(), false, s.motion, stream)?;
                    out.push(self.frame(b, pts + dur / 2.0));
                }
            }
            Mode::Film => {
                let buf = match best {
                    _ if still_combed => self.deinterlace(&pb, &cb, &nb, keep, true, s.motion, stream)?,
                    Match::Current => cb.clone(),
                    Match::Previous => self.weave(&cb, &pb, keep, stream)?,
                    Match::Next => self.weave(&cb, &nb, keep, stream)?,
                };
                self.cycle.push(Matched { buf, pts, diff });
                if self.cycle.len() == 5 {
                    out.extend(self.release_cycle(true));
                }
            }
        }
        stream.sync()?;
        let ms = started.elapsed().as_secs_f32() * 1000.0;
        if let Some(f) = out.first_mut() {
            f.deint_ms = Some(ms);
        }
        Ok(out)
    }

    /// history[cur]'s luma (`cb`) measured against its neighbours' (`pb`, `nb`): METRICS
    /// bytes, as 32-bit words.
    #[cfg(not(target_os = "macos"))]
    fn measure(
        &mut self,
        pb: &FrameBuf,
        cb: &FrameBuf,
        nb: &FrameBuf,
        keep: Parity,
        stream: &Stream,
    ) -> Result<Vec<u32>> {
        let luma = cb.shapes()[0];
        let (lp, lc, ln) = (pb.planes[0].0.ptr(), cb.planes[0].0.ptr(), nb.planes[0].0.ptr());
        // Woven: the kept field from this picture, the other from each candidate.
        let weave = |other: u64| if keep == Parity::Top { (lc, other) } else { (other, lc) };
        self.metrics.fill(0, stream)?;
        let m = self.metrics.ptr();
        let field = field_shape(luma, keep);
        let off = field_offset(luma, keep);
        let other = field_shape(luma, keep.other());
        let other_off = field_offset(luma, keep.other());
        let diffs = m + (3 * COMB_BYTES) as u64;
        // SAFETY: our buffers, each holding a plane of `luma`'s shape; the metrics buffer
        // holds METRICS bytes.
        unsafe {
            for (i, other) in [lc, lp, ln].into_iter().enumerate() {
                let (t, b) = weave(other);
                self.kernels.comb(stream, luma, t, b, COMB_THRESHOLD, m + (i * COMB_BYTES) as u64)?;
            }
            self.kernels.frame_diff(stream, field, lc + off, lp + off, diffs)?;
            let (o, oc) = (other_off, lc + other_off);
            self.kernels.frame_diff(stream, other, oc, lp + o, diffs + DIFF_BYTES as u64)?;
            self.kernels.frame_diff(stream, other, oc, ln + o, diffs + 2 * DIFF_BYTES as u64)?;
        }
        self.read_metrics(stream, METRICS)
    }

    fn frame(&mut self, buf: Arc<FrameBuf>, pts: f64) -> Frame {
        // Watched progressive video, found progressive: nothing to tell.
        let quiet = self.watching && self.mode == Mode::Progressive;
        Frame {
            pts,
            layout: buf.layout,
            src: Src::Gpu(buf),
            deint_ms: None,
            note: if quiet { None } else { self.note.clone() },
            rate: if quiet { None } else { self.rate() },
        }
    }

    /// Frames a second made, in the mode it's in.
    fn rate(&self) -> Option<f64> {
        if self.duration <= 0.0 {
            return None;
        }
        let fps = 1.0 / self.duration;
        Some(match self.mode {
            Mode::Film => fps * 0.8,
            Mode::Video if self.field_rate => fps * 2.0,
            _ => fps,
        })
    }

    /// The film frames waiting: with `decimate`, a whole cycle of five, the one most like
    /// the frame before it dropped and the rest timed evenly; otherwise all, as they were.
    fn release_cycle(&mut self, decimate: bool) -> Vec<Frame> {
        let cycle = std::mem::take(&mut self.cycle);
        if cycle.is_empty() {
            return Vec::new();
        }
        if !decimate || cycle.len() < 5 {
            return cycle.into_iter().map(|m| self.frame(m.buf, m.pts)).collect();
        }
        let drop = cycle.iter().enumerate().min_by_key(|(_, m)| m.diff).map(|(i, _)| i).expect("five");
        let base = cycle[0].pts;
        let span = cycle.len() as f64 * if self.duration > 0.0 { self.duration } else { 1.0 / 30.0 };
        let kept = cycle.into_iter().enumerate().filter(|&(i, _)| i != drop).map(|(_, m)| m).collect::<Vec<_>>();
        let step = span / kept.len() as f64;
        kept.into_iter().enumerate().map(|(i, m)| self.frame(m.buf, base + i as f64 * step)).collect()
    }

    /// Takes in one picture's evidence and settles what the section is.
    fn decide(&mut self, class: Class, s: &Deinterlace) {
        self.evidence.push_back(class);
        if self.evidence.len() > WINDOW {
            self.evidence.pop_front();
        }
        self.since_combed = if class == Class::Combed { 0 } else { self.since_combed.saturating_add(1) };
        let count = |c: Class| self.evidence.iter().filter(|&&e| e == c).count();
        let (combed, matched, clean) = (count(Class::Combed), count(Class::Matched), count(Class::Clean));
        let old = self.mode;
        self.field_rate = s.field_rate;
        let (need_combed, need_matched) = if self.watching { (WATCHED_COMBED, WATCHED_MATCHED) } else { (4, 4) };
        if s.mode == DeintMode::Always || combed >= need_combed {
            self.mode = Mode::Video;
        } else if s.film && matched >= need_matched && combed <= 1 {
            self.mode = Mode::Film;
        } else if clean >= PROGRESSIVE_CLEAN && matched == 0 && self.since_combed >= PROGRESSIVE_SINCE_COMBED {
            self.mode = Mode::Progressive;
        }
        if self.mode != old {
            log::debug!("fields: {old:?} to {:?} (combed {combed}, matched {matched}, clean {clean})", self.mode);
        }
        let key = (self.mode, s.field_rate, s.motion, self.history.back().is_some_and(|h| h.tff));
        if self.noted != Some(key) {
            self.noted = Some(key);
            self.note = Some(self.describe(s).into());
        }
    }

    /// "480i, film: 3:2 pulldown taken out, 23.976p".
    fn describe(&self, s: &Deinterlace) -> String {
        let Some(h) = self.history.back() else { return String::new() };
        let lines = h.buf.layout.height;
        let fps = if self.duration > 0.0 { 1.0 / self.duration } else { 0.0 };
        let order = if h.tff { "top field first" } else { "bottom field first" };
        let rate = |r: f64| format!("{:.3}", r).trim_end_matches('0').trim_end_matches('.').to_string();
        let how = if s.motion { "motion compensated" } else { "motion adaptive" };
        match self.mode {
            Mode::Film => format!("{lines}i, film: 3:2 pulldown taken out, {}p", rate(fps * 0.8)),
            Mode::Video if s.field_rate => {
                format!("{lines}i ({order}), video: each field a frame ({how}), {}p", rate(fps * 2.0))
            }
            Mode::Video => format!("{lines}i ({order}), video: deinterlaced ({how}), {}p", rate(fps)),
            Mode::Progressive => format!("{lines}i, progressive inside: woven as it is, {}p", rate(fps)),
        }
    }

    /// `cur`'s `keep` field made a whole frame, into a new buffer.
    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    fn deinterlace(
        &mut self,
        prev: &FrameBuf,
        cur: &FrameBuf,
        next: &FrameBuf,
        keep: Parity,
        first: bool,
        mc: bool,
        stream: &Stream,
    ) -> Result<Arc<FrameBuf>> {
        let out = self.buffer(cur.layout)?;
        for (i, shape) in cur.shapes().into_iter().enumerate() {
            let edge_step = edge_step(&cur.layout, i);
            // Luma's moved along its motion; chroma's filled in as it is (the checks keep it
            // from combing).
            let motion = if mc && i == 0 { Some(self.motion(shape)?) } else { None };
            let (pp, cp, np) = (prev.planes[i].0.ptr(), cur.planes[i].0.ptr(), next.planes[i].0.ptr());
            // SAFETY: our buffers, all of this layout; `out` is held by nobody else; the
            // motion buffer's sized for the plane.
            unsafe {
                if let Some(m) = motion {
                    self.kernels.mc_search(stream, shape, pp, cp, np, keep, first, m)?;
                }
                self.kernels.bwdif(
                    stream,
                    shape,
                    prev.planes[i].0.ptr(),
                    cur.planes[i].0.ptr(),
                    next.planes[i].0.ptr(),
                    out.planes[i].0.ptr(),
                    keep,
                    first,
                    motion,
                    edge_step,
                    learned(i),
                )?;
            }
        }
        Ok(out)
    }

    /// Where a plane of `shape`'s block motion goes.
    #[cfg(not(target_os = "macos"))]
    fn motion(&mut self, shape: Shape) -> Result<Motion> {
        let (stride, bytes) = Motion::size(shape.width, shape.height);
        if self.motion.as_ref().is_none_or(|m| m.len() < bytes) {
            self.motion = Some(DeviceBuffer::new(self.cuda, bytes)?);
        }
        Ok(Motion { ptr: self.motion.as_ref().expect("made").ptr(), stride })
    }

    /// `cur`'s `keep` field woven with `other`'s other field, into a new buffer.
    #[cfg(not(target_os = "macos"))]
    fn weave(&mut self, cur: &FrameBuf, other: &FrameBuf, keep: Parity, stream: &Stream) -> Result<Arc<FrameBuf>> {
        let out = self.buffer(cur.layout)?;
        for (i, shape) in cur.shapes().into_iter().enumerate() {
            for (parity, from) in [(keep, cur), (keep.other(), other)] {
                let off = field_offset(shape, parity);
                let rows = field_shape(shape, parity).height as usize;
                let pitch = shape.pitch * 2;
                let copy = Copy2d {
                    src: Mem::Device { ptr: from.planes[i].0.ptr() + off, pitch },
                    dst: Mem::Device { ptr: out.planes[i].0.ptr() + off, pitch },
                    row_bytes: (shape.width * shape.bytes) as usize,
                    rows,
                };
                // SAFETY: rows of our buffers, all of this layout.
                unsafe { copy.enqueue(stream)? };
            }
        }
        Ok(out)
    }
}

/// Samples apart that plane `i` of `layout` is filled in along edges by (see `bwdif`).
fn edge_step(layout: &Layout, i: usize) -> u32 {
    // (SHARPSIGHT_NO_EDGES: straight up and down only, for comparing.)
    static EDGES: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var_os("SHARPSIGHT_NO_EDGES").is_none());
    // Interleaved chroma's U and V alternate along the row.
    match (*EDGES, i > 0 && layout.interleaved) {
        (false, _) => 0,
        (true, true) => 2,
        (true, false) => 1,
    }
}

/// How plane `i`'s moving rows are filled in (`bwdif`'s `learned`).
fn learned(i: usize) -> u32 {
    // (SHARPSIGHT_LEARNED=0, 1 or 2: luma along edges, or by the trained interpolator without or with its say over motion compensation, not the temporal network; for comparing.)
    static LEARNED: std::sync::LazyLock<u32> =
        std::sync::LazyLock::new(|| std::env::var("SHARPSIGHT_LEARNED").ok().and_then(|v| v.parse().ok()).unwrap_or(3));
    if i == 0 { *LEARNED } else { 0 }
}

/// For checking quality: appends `frame`'s luma (rows of 8- or 16-bit samples, no padding)
/// to `path`.
pub fn dump_luma(frame: &Frame, path: &std::path::Path) -> Result<()> {
    use std::io::Write;
    let bytes = read_luma(frame)?;
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(&bytes)?;
    Ok(())
}

/// A frame's luma plane, as its raw samples, row after row (no padding).
pub fn read_luma(frame: &Frame) -> Result<Vec<u8>> {
    let (rb, rows) = frame.layout.plane_sizes()[0];
    let mut bytes = vec![0u8; rb * rows];
    #[cfg(target_os = "macos")]
    if let Src::Gpu(b) = &frame.src {
        metal::read_plane(b, 0, &mut bytes);
        return Ok(bytes);
    }
    let device = match &frame.src {
        Src::Gpu(b) => Some((b.ptrs()[0], b.planes[0].1)),
        Src::Picture(p) => match &p.planes {
            Planes::Cuda { ptrs, pitches } => Some((ptrs[0], pitches[0])),
            Planes::Host { ptrs, pitches } => {
                for y in 0..rows {
                    // SAFETY: the picture's luma, `rows` rows of at least `rb` bytes.
                    let row = unsafe { std::slice::from_raw_parts(ptrs[0].add(y * pitches[0]), rb) };
                    bytes[y * rb..][..rb].copy_from_slice(row);
                }
                None
            }
        },
    };
    if let Some((ptr, pitch)) = device {
        read_device(ptr, pitch, rb, rows, &mut bytes)?;
    }
    Ok(bytes)
}

/// `rows` rows of `rb` bytes from GPU memory at `ptr`, `pitch` apart, into `bytes`.
#[cfg(not(target_os = "macos"))]
fn read_device(ptr: u64, pitch: usize, rb: usize, rows: usize, bytes: &mut [u8]) -> Result<()> {
    let cuda = Cuda::get()?;
    cuda.enter()?;
    let stream = Stream::new(cuda)?;
    let host = PinnedBuffer::new(cuda, rb * rows)?;
    let copy = Copy2d { src: Mem::Device { ptr, pitch }, dst: host.mem(rb), row_bytes: rb, rows };
    // SAFETY: the frame's luma into our buffer, synced before it's read.
    unsafe { copy.enqueue(&stream)? };
    stream.sync()?;
    bytes.copy_from_slice(&host.bytes()[..rb * rows]);
    Ok(())
}

/// What a picture is, from how combed it is woven with its own other field (`tc`), and
/// the previous and next pictures' (`tp`, `tn`; infinite where there's none), in combed
/// samples, of `area`; `rep_p` and `rep_n`: its other field repeats that neighbour's.
///
/// Shot interlaced, a picture's own fields are a field apart in time, as are the
/// previous picture's other field: woven either way, it combs about as much. Progressive
/// (or matched film), its own fields go together: woven with either neighbour's combs
/// far more (unless it's the same field, repeated). Telecined, its own may not: a
/// neighbour's goes with it far better.
fn classify(tc: f64, tp: f64, tn: f64, rep_p: bool, rep_n: bool, area: f64) -> Class {
    let alts = [tp, tn].into_iter().filter(|t| t.is_finite());
    let (lo, hi) = alts.fold((f64::INFINITY, 0.0f64), |(lo, hi), t| (lo.min(t), hi.max(t)));
    if !lo.is_finite() {
        return Class::Still;
    }
    // Nothing moved enough to tell: however it's woven, about the same.
    let margin = 0.002 * area;
    if hi - tc.min(lo) < margin {
        return Class::Still;
    }
    if lo < 0.4 * tc && tc - lo > margin {
        return Class::Matched;
    }
    if !tp.is_finite() || !tn.is_finite() {
        // At the start or end: one neighbour can't tell progressive from interlaced.
        return Class::Still;
    }
    if (rep_p || tp > 2.0 * tc) && (rep_n || tn > 2.0 * tc) {
        return Class::Clean;
    }
    Class::Combed
}

/// A picture flagged progressive's class (from [`classify`]): combed only where it's clear.
fn watched(class: Class, tc: f64, tp: f64, tn: f64) -> Class {
    if class == Class::Combed && tp.min(tn) >= WATCHED_RATIO * tc { Class::Still } else { class }
}

/// One field of a plane, as a plane of its own (every other row).
fn field_shape(s: Shape, parity: Parity) -> Shape {
    let rows = match parity {
        Parity::Top => s.height.div_ceil(2),
        Parity::Bottom => s.height / 2,
    };
    Shape { height: rows, pitch: s.pitch * 2, ..s }
}

fn field_offset(s: Shape, parity: Parity) -> u64 {
    if parity == Parity::Bottom { s.pitch as u64 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes() {
        let area = 720.0 * 480.0;
        // Measured on telecined, interlaced and progressive test clips.
        assert_eq!(classify(3438.0, 14989.0, 15519.0, false, false, area), Class::Clean);
        assert_eq!(classify(15522.0, 3464.0, 24409.0, false, false, area), Class::Matched);
        assert_eq!(classify(17345.0, 3404.0, 17376.0, false, false, area), Class::Matched);
        assert_eq!(classify(3415.0, 3416.0, 17329.0, true, false, area), Class::Clean);
        assert_eq!(classify(8943.0, 4570.0, 20016.0, false, false, area), Class::Combed);
        assert_eq!(classify(8851.0, 6964.0, 18176.0, false, false, area), Class::Combed);
        assert_eq!(classify(6333.0, 6989.0, 17043.0, false, false, area), Class::Combed);
        assert_eq!(classify(5882.0, 8076.0, 16024.0, false, false, area), Class::Combed);
        assert_eq!(classify(3000.0, 3100.0, 3050.0, false, false, area), Class::Still);
        // Flagged progressive: shot interlaced, still combed; progressive detail moving a
        // little (a slow pan, at 60p), not.
        assert_eq!(
            watched(classify(45300.0, 45100.0, 46000.0, false, false, area), 45300.0, 45100.0, 46000.0),
            Class::Combed
        );
        assert_eq!(
            watched(classify(19800.0, 31900.0, 32100.0, false, false, area), 19800.0, 31900.0, 32100.0),
            Class::Still
        );
        // The first picture of interlaced video.
        assert_eq!(classify(10046.0, f64::INFINITY, 23985.0, false, false, area), Class::Still);
    }

    #[test]
    fn fields_of_a_plane() {
        let s = Shape { width: 720, height: 481, bytes: 1, pitch: 768 };
        assert_eq!(field_shape(s, Parity::Top).height, 241);
        assert_eq!(field_shape(s, Parity::Bottom).height, 240);
        assert_eq!(field_shape(s, Parity::Bottom).pitch, 1536);
        assert_eq!(field_offset(s, Parity::Bottom), 768);
    }
}
