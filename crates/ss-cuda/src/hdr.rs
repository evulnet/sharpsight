//! SDR video made HDR by a formula (`kernels/hdr.cu`): RGBA8 in, HDR10 RGB10A2 (PQ, BT.2020)
//! out, as RTX HDR does, with the same settings.

use std::sync::OnceLock;

use anyhow::{Context, Result};

use crate::kernels::{Function, Module, arg};
use crate::{Cuda, DevicePtr, Stream};

#[repr(C)]
struct HdrArgs {
    src: u64,
    dst: u64,
    src_pitch: i32,
    dst_pitch: i32,
    w: i32,
    h: i32,
    white: f32,
    peak: f32,
    knee: f32,
    bend: f32,
    saturation: f32,
    deband: i32,
    frame: u32,
}

/// The stretch, from RTX HDR's settings and the display's SDR white.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrLook {
    /// SDR white, nits: where the middle tones stay.
    pub white: f32,
    /// The brightest it goes, nits.
    pub peak: f32,
    /// Linear light (SDR white 1) where the stretch starts.
    pub knee: f32,
    /// The curve's power above the knee (over 1).
    pub bend: f32,
    /// 1 neutral.
    pub saturation: f32,
    pub deband: bool,
}

/// Where the stretch starts: linear 0.4, 68% of the signal; below, SDR's as it was.
pub const KNEE: f32 = 0.4;

impl HdrLook {
    /// From RTX HDR's sliders: `middle_gray` 10–100 (50: the display's SDR white as set),
    /// `contrast` and `saturation` 0–200 (100 neutral), `peak_nits`.
    pub fn from_settings(
        sdr_white: f32,
        middle_gray: u32,
        contrast: u32,
        saturation: u32,
        peak_nits: u32,
        deband: bool,
    ) -> Self {
        let white = sdr_white * middle_gray as f32 / 50.0;
        Self {
            white,
            peak: (peak_nits as f32).max(white),
            knee: KNEE,
            bend: 1.5 + 1.5 * contrast as f32 / 100.0,
            saturation: saturation as f32 / 100.0,
            deband,
        }
    }
}

pub struct SdrToHdr {
    f: Function,
    _module: Module,
}

impl SdrToHdr {
    pub fn get(cuda: &'static Cuda) -> Result<&'static SdrToHdr> {
        static S: OnceLock<Result<SdrToHdr, String>> = OnceLock::new();
        S.get_or_init(|| Self::load(cuda).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn load(cuda: &'static Cuda) -> Result<Self> {
        let m = Module::load(cuda, include_str!("../kernels/hdr.ptx"), "the SDR to HDR kernel")
            .context("Sharpsight's GPU code wouldn't load (is the driver too old?)")?;
        Ok(Self { f: m.function("sdr_to_hdr")?, _module: m })
    }

    /// Queues `src` (RGBA8, `width` by `height`) made HDR into `dst` (RGB10A2). `frame`
    /// varies the debanding noise.
    ///
    /// # Safety
    /// Both must hold the picture at their pitches, and stay valid until the stream's past
    /// this.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn apply(
        &self,
        stream: &Stream,
        src: (DevicePtr, usize),
        dst: (DevicePtr, usize),
        width: u32,
        height: u32,
        look: HdrLook,
        frame: u32,
    ) -> Result<()> {
        let mut a = HdrArgs {
            src: src.0,
            dst: dst.0,
            src_pitch: src.1 as i32,
            dst_pitch: dst.1 as i32,
            w: width as i32,
            h: height as i32,
            white: look.white,
            peak: look.peak,
            knee: look.knee,
            bend: look.bend,
            saturation: look.saturation,
            deband: look.deband as i32,
            frame,
        };
        let mut args = [arg(&mut a)];
        // SAFETY: the arguments match the kernel's; the caller vouches for the memory.
        unsafe { self.f.launch_2d(stream, width, height, &mut args) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_match_the_kernel() {
        // Padded to 8, as the kernel's struct is.
        assert_eq!(std::mem::size_of::<HdrArgs>(), 2 * 8 + 4 * 4 + 5 * 4 + 2 * 4 + 4);
    }

    #[test]
    fn defaults_keep_sdr_white_and_reach_the_peak() {
        let l = HdrLook::from_settings(203.0, 50, 100, 100, 650, true);
        assert_eq!((l.white, l.peak, l.bend, l.saturation), (203.0, 650.0, 3.0, 1.0));
        // A white set above the peak: the peak follows it (no stretch down).
        assert_eq!(HdrLook::from_settings(400.0, 100, 100, 100, 650, true).peak, 800.0);
    }

    /// The formula again, on the CPU (as scripts/hdr-check/sdr_to_hdr.py has it, debanding
    /// off): the 10-bit codes of one pixel.
    fn cpu(l: &HdrLook, p: [u8; 3]) -> [u32; 3] {
        let lin = p.map(|c| (c as f32 / 255.0).powf(2.4));
        let y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        let out = if y <= l.knee {
            y
        } else {
            let r = (l.peak / l.white - l.knee) / (1.0 - l.knee);
            let u = ((y - l.knee) / (1.0 - l.knee)).min(1.0);
            l.knee + (1.0 - l.knee) * (u + (r - 1.0) * u.powf(l.bend))
        };
        let o = lin.map(|c| {
            let v = if y > 1e-6 { out * (1.0 + l.saturation * (c / y - 1.0)) } else { c };
            v.max(0.0) * l.white
        });
        let m =
            [[0.6274040, 0.3292820, 0.0433136], [0.0690970, 0.9195400, 0.0113612], [0.0163916, 0.0880132, 0.8955950]];
        let pq = |n: f32| {
            let p = (n / 10000.0).max(0.0).powf(0.1593017578125);
            ((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p)).powf(78.84375)
        };
        std::array::from_fn(|i| {
            let n = m[i][0] * o[0] + m[i][1] * o[1] + m[i][2] * o[2];
            (pq(n) * 1023.0).round().clamp(0.0, 1023.0) as u32
        })
    }

    /// Needs an NVIDIA GPU (run with --ignored when it's free).
    #[test]
    #[ignore]
    fn kernel_matches_the_formula() {
        use crate::{Copy2d, DeviceBuffer, Mem, Stream};
        let cuda = Cuda::get().unwrap();
        let stream = Stream::new(cuda).unwrap();
        // Every grey, and colours: saturated, pale, dark, bright.
        let mut px: Vec<[u8; 3]> = (0..=255u8).map(|v| [v, v, v]).collect();
        for r in (0..=255u32).step_by(51) {
            for g in (0..=255u32).step_by(51) {
                for b in (0..=255u32).step_by(51) {
                    px.push([r as u8, g as u8, b as u8]);
                }
            }
        }
        let (w, h) = (px.len() as u32, 1u32);
        let src: Vec<u8> = px.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        let (sbuf, spitch) = DeviceBuffer::rows(cuda, w as usize * 4, 1).unwrap();
        let (dbuf, dpitch) = DeviceBuffer::rows(cuda, w as usize * 4, 1).unwrap();
        let mut out = vec![0u8; w as usize * 4];
        for look in [
            HdrLook::from_settings(203.0, 50, 100, 100, 650, false),
            HdrLook::from_settings(203.0, 70, 40, 160, 1000, false),
        ] {
            // SAFETY: the buffers hold the row, and live past the syncs.
            unsafe {
                Copy2d {
                    src: Mem::Host { ptr: src.as_ptr().cast(), pitch: spitch },
                    dst: Mem::Device { ptr: sbuf.ptr(), pitch: spitch },
                    row_bytes: w as usize * 4,
                    rows: 1,
                }
                .enqueue(&stream)
                .unwrap();
                SdrToHdr::get(cuda)
                    .unwrap()
                    .apply(&stream, (sbuf.ptr(), spitch), (dbuf.ptr(), dpitch), w, h, look, 0)
                    .unwrap();
                Copy2d {
                    src: Mem::Device { ptr: dbuf.ptr(), pitch: dpitch },
                    dst: Mem::Host { ptr: out.as_mut_ptr().cast_const().cast(), pitch: dpitch },
                    row_bytes: w as usize * 4,
                    rows: 1,
                }
                .enqueue(&stream)
                .unwrap();
            }
            stream.sync().unwrap();
            let mut worst = 0;
            for (i, p) in px.iter().enumerate() {
                let v = u32::from_le_bytes(out[i * 4..i * 4 + 4].try_into().unwrap());
                let got = [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023];
                assert_eq!(v >> 30, 3);
                let want = cpu(&look, *p);
                for c in 0..3 {
                    worst = worst.max(got[c].abs_diff(want[c]));
                }
                assert!(got.iter().zip(want).all(|(g, w)| g.abs_diff(w) <= 1), "{p:?}: {got:?}, not {want:?}");
            }
            eprintln!("{look:?}: {} pixels, at most {worst} code off", px.len());
        }
    }
}
