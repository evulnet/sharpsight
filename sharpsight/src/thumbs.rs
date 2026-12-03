//! Thumbnails for the seek bar: pictures from the keyframe at or before the time hovered
//! over, decoded by a second reader of the file on a thread of its own, made small on the
//! CPU, and kept.

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};

use anyhow::Result;
use sharpsight_cuda::kernels::{Primaries, Transfer, YuvMatrix};
use sharpsight_cuda::{Copy2d, Cuda, Mem, PinnedBuffer, Stream};

use crate::source::ffmpeg::Stills;
use crate::source::{Picture, Planes};

/// Thumbnails this wide (in pixels), as tall as the picture's shape makes them.
pub const WIDTH: u32 = 320;
/// Thumbnails kept, at most.
const KEPT: usize = 400;

/// A thumbnail: RGBA, `width` by `height`, of the picture at `pts`.
pub struct Thumb {
    pub pts: f64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Asks for thumbnails and keeps them, for one file.
pub struct Thumbs {
    requests: Sender<(u64, f64)>,
    results: Receiver<(u64, Option<Thumb>)>,
    /// Kept, by slot (the time hovered over, in steps of [`Thumbs::step`]).
    kept: HashMap<u64, Option<Thumb>>,
    order: VecDeque<u64>,
    asked: Option<u64>,
    step: f64,
    /// Bumped when a thumbnail's in, for the window's texture.
    pub generation: u64,
}

impl Thumbs {
    /// For `path`, `duration` long; `wake` is called when a thumbnail's ready.
    pub fn start(path: PathBuf, duration: f64, aspect: f64, turns: u32, wake: impl Fn() + Send + 'static) -> Self {
        let (requests, rx) = channel::<(u64, f64)>();
        let (tx, results) = channel();
        std::thread::Builder::new()
            .name("thumbnails".into())
            .spawn(move || {
                let mut stills = None;
                while let Ok(mut req) = rx.recv() {
                    // Only the latest of what's waiting: the pointer's moved on.
                    while let Ok(r) = rx.try_recv() {
                        req = r;
                    }
                    if stills.is_none() {
                        match Stills::open(&path) {
                            Ok(s) => stills = Some(s),
                            Err(e) => {
                                log::warn!("thumbnails: {e:#}");
                                return;
                            }
                        }
                    }
                    let s = stills.as_mut().expect("opened");
                    let thumb = match s.at(req.1).and_then(|p| p.map(|p| thumbnail(&p, aspect, turns)).transpose()) {
                        Ok(t) => t,
                        Err(e) => {
                            log::debug!("thumbnail at {:.1}: {e:#}", req.1);
                            None
                        }
                    };
                    if tx.send((req.0, thumb)).is_err() {
                        return;
                    }
                    wake();
                }
            })
            .expect("starting the thumbnail thread");
        // About 500 across the file, but no finer than a second.
        let step = (duration / 500.0).max(1.0);
        Self { requests, results, kept: HashMap::new(), order: VecDeque::new(), asked: None, step, generation: 0 }
    }

    /// The thumbnail for `secs`, if it's been made; asks for it if not.
    pub fn get(&mut self, secs: f64) -> Option<&Thumb> {
        self.take();
        let slot = (secs.max(0.0) / self.step) as u64;
        if !self.kept.contains_key(&slot) && self.asked != Some(slot) {
            self.asked = Some(slot);
            let _ = self.requests.send((slot, (slot as f64 + 0.5) * self.step));
        }
        if let Some(t) = self.kept.get(&slot) {
            return t.as_ref();
        }
        // Meanwhile, the nearest made.
        let near = self
            .order
            .iter()
            .filter(|s| self.kept.get(s).is_some_and(Option::is_some))
            .min_by_key(|s| s.abs_diff(slot))?;
        if near.abs_diff(slot) as f64 * self.step > 30.0 {
            return None;
        }
        self.kept.get(near).and_then(Option::as_ref)
    }

    /// Takes what's been made.
    fn take(&mut self) {
        while let Ok((slot, thumb)) = self.results.try_recv() {
            if self.asked == Some(slot) {
                self.asked = None;
            }
            if self.kept.insert(slot, thumb).is_none() {
                self.order.push_back(slot);
            }
            self.generation += 1;
            while self.order.len() > KEPT {
                if let Some(old) = self.order.pop_front() {
                    self.kept.remove(&old);
                }
            }
        }
    }
}

/// `p` made [`WIDTH`] wide, as RGBA (sRGB-ish: HDR is tone mapped roughly).
fn thumbnail(p: &Picture, aspect: f64, turns: u32) -> Result<Thumb> {
    let l = p.layout;
    let planes = host_planes(p)?;
    let (w, h) = (WIDTH, ((WIDTH as f64 / aspect.max(0.1)).round() as u32).clamp(8, 4 * WIDTH));
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let sample = |plane: usize, x: u32, y: u32| -> f32 {
        let (data, pitch) = (&planes[plane].0, planes[plane].1);
        let i = y as usize * pitch + x as usize * l.bytes as usize;
        let v = if l.bytes == 1 {
            data[i] as u32
        } else {
            let v = u16::from_le_bytes([data[i], data[i + 1]]) as u32;
            if l.msb_aligned { v >> (16 - l.bits) } else { v }
        };
        v as f32
    };
    let max = ((1u32 << l.bits) - 1) as f32;
    let scale = (1u32 << (l.bits.max(8) - 8)) as f32;
    let (sx, sy) = l.chroma_shift;
    let (cw, ch) = (l.width.div_ceil(1 << sx), l.height.div_ceil(1 << sy));
    let kr_kb = match l.matrix {
        YuvMatrix::Bt601 => (0.299, 0.114),
        YuvMatrix::Bt2020 => (0.2627, 0.0593),
        YuvMatrix::Fcc => (0.30, 0.11),
        YuvMatrix::Smpte240 => (0.212, 0.087),
        _ => (0.2126, 0.0722),
    };
    let hdr = matches!(l.colours.transfer, Transfer::Pq | Transfer::Hlg);
    let bt2020 = l.colours.primaries == Primaries::Bt2020;
    for oy in 0..h {
        for ox in 0..w {
            // A 2x2 average of luma about the point, and the chroma there.
            let fx = (ox as f32 + 0.5) * l.width as f32 / w as f32;
            let fy = (oy as f32 + 0.5) * l.height as f32 / h as f32;
            let (x0, y0) = ((fx as u32).min(l.width - 1), (fy as u32).min(l.height - 1));
            let (x1, y1) = ((x0 + 1).min(l.width - 1), (y0 + 1).min(l.height - 1));
            let luma = (sample(0, x0, y0) + sample(0, x1, y0) + sample(0, x0, y1) + sample(0, x1, y1)) / 4.0;
            let (cx, cy) = ((x0 >> sx).min(cw - 1), (y0 >> sy).min(ch - 1));
            let (a, b) = if l.interleaved {
                (sample(1, cx * 2, cy), sample(1, cx * 2 + 1, cy))
            } else {
                (sample(1, cx, cy), sample(2, cx, cy))
            };
            let rgb = if l.matrix == YuvMatrix::Gbr {
                // Planes are G, B, R.
                let n = |v: f32| if l.full_range { v / max } else { (v - 16.0 * scale) / (219.0 * scale) };
                [n(b), n(luma), n(a)]
            } else {
                let (y, u, v) = if l.full_range {
                    (luma / max, (a - 128.0 * scale) / max, (b - 128.0 * scale) / max)
                } else {
                    (
                        (luma - 16.0 * scale) / (219.0 * scale),
                        (a - 128.0 * scale) / (224.0 * scale),
                        (b - 128.0 * scale) / (224.0 * scale),
                    )
                };
                let (kr, kb) = kr_kb;
                let kg = 1.0 - kr - kb;
                let r = y + 2.0 * (1.0 - kr) * v;
                let bl = y + 2.0 * (1.0 - kb) * u;
                let g = (y - kr * r - kb * bl) / kg;
                [r, g, bl]
            };
            let rgb = if hdr { tone_map(rgb, l.colours.transfer, bt2020) } else { rgb };
            for c in rgb {
                rgba.push((c.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
            rgba.push(255);
        }
    }
    // Turned upright.
    let (px, w, h) = crate::source::turned(rgba.as_chunks::<4>().0, w, h, turns);
    Ok(Thumb { pts: p.pts, width: w, height: h, rgba: px.concat() })
}

/// HDR as SDR, roughly: to light (BT.2020 primaries made BT.709's if `bt2020`), SDR white
/// (203 nits) at 1, highlights rolled off (on the largest component), then gamma.
fn tone_map(c: [f32; 3], transfer: Transfer, bt2020: bool) -> [f32; 3] {
    let nits = c.map(|e| {
        let e = e.clamp(0.0, 1.0);
        match transfer {
            Transfer::Pq => {
                let (m1, m2, c1, c2, c3) = (0.159_301_76, 78.84375, 0.8359375, 18.851_563, 18.6875);
                let p = e.powf(1.0 / m2);
                10000.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
            }
            // HLG, taken as 1000 nits at its top.
            _ => {
                let (a, b, cc) = (0.178_832_77, 0.284_668_92, 0.559_910_7);
                let lin = if e <= 0.5 { e * e / 3.0 } else { (((e - cc) / a).exp() + b) / 12.0 };
                lin * 1000.0
            }
        }
    });
    let lin = if bt2020 {
        let [r, g, b] = nits;
        [
            1.6605 * r - 0.5876 * g - 0.0728 * b,
            -0.1246 * r + 1.1329 * g - 0.0083 * b,
            -0.0182 * r - 0.1006 * g + 1.1187 * b,
        ]
    } else {
        nits
    };
    // Rolled off on the largest component, so hues hold (as the player's own does).
    let rel = lin.map(|n| n.max(0.0) / 203.0);
    let m = rel[0].max(rel[1]).max(rel[2]);
    let k = if m > 0.0 { (m / (1.0 + m / 4.0) * 1.25).min(1.0) / m } else { 0.0 };
    rel.map(|x| (x * k).min(1.0).powf(1.0 / 2.2))
}

/// The picture's planes in host memory: (bytes, pitch).
fn host_planes(p: &Picture) -> Result<Vec<(Vec<u8>, usize)>> {
    let sizes = p.layout.plane_sizes();
    match &p.planes {
        Planes::Host { ptrs, pitches } => Ok(sizes
            .iter()
            .enumerate()
            .map(|(i, &(rb, rows))| {
                let len = pitches[i] * (rows - 1) + rb;
                // SAFETY: the picture's plane, `rows` rows `pitch` apart of at least `rb`.
                (unsafe { std::slice::from_raw_parts(ptrs[i], len) }.to_vec(), pitches[i])
            })
            .collect()),
        Planes::Cuda { ptrs, pitches } => {
            let cuda = Cuda::get()?;
            cuda.enter()?;
            let stream = Stream::new(cuda)?;
            let mut out = Vec::new();
            for (i, &(rb, rows)) in sizes.iter().enumerate() {
                let host = PinnedBuffer::new(cuda, rb * rows)?;
                let copy = Copy2d {
                    src: Mem::Device { ptr: ptrs[i], pitch: pitches[i] },
                    dst: host.mem(rb),
                    row_bytes: rb,
                    rows,
                };
                // SAFETY: the picture's plane into our buffer, synced before it's read.
                unsafe { copy.enqueue(&stream)? };
                stream.sync()?;
                out.push((host.bytes()[..rb * rows].to_vec(), rb));
            }
            Ok(out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pq_tone_map_keeps_sdr_white_white_ish() {
        // 203 nits in PQ is about 0.58.
        let c = tone_map([0.58; 3], Transfer::Pq, true);
        assert!(c[0] > 0.85 && c[0] <= 1.0, "{c:?}");
        let black = tone_map([0.0; 3], Transfer::Pq, true);
        assert!(black[0] < 0.01);
        // HLG's halves meet.
        let lo = tone_map([0.499; 3], Transfer::Hlg, false)[0];
        let hi = tone_map([0.501; 3], Transfer::Hlg, false)[0];
        assert!((lo - hi).abs() < 0.01, "{lo} {hi}");
    }
}
