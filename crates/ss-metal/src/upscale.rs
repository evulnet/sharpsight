//! Sharpsight's own 2x upscaler on Metal (`shaders/upscale.metal`, ss-cuda's upscale.rs):
//! from the luma of the frame and the two before it, the detail a bicubic upscale misses.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};

use crate::metal::{Args, Batch, Buffer, Metal, Pipeline, Use};
pub use crate::nn::Step;
use crate::nn::{Channels, Network};
use crate::weights::{self, Net};

/// Which of the upscaler's networks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpscaleNet {
    /// Works at half the video's size: the usual one.
    Half,
    /// Works at the video's own size: more work, for more detail.
    Full,
}

impl UpscaleNet {
    fn header(self) -> &'static str {
        match self {
            Self::Half => include_str!("../../ss-cuda/kernels/upscale_nn.h"),
            Self::Full => include_str!("../../ss-cuda/kernels/upscale_full_nn.h"),
        }
    }
}

/// The memory a picture's size needs: the frames' luma, and the network's channels.
pub struct UpscaleBuffers {
    net: UpscaleNet,
    width: u32,
    height: u32,
    history: [Buffer; 3],
    newest: usize,
    /// Frames in `history` that are this run's (0 to 3).
    held: usize,
    channels: Channels,
}

impl UpscaleBuffers {
    pub fn fits(&self, net: UpscaleNet, width: u32, height: u32) -> bool {
        (self.net, self.width, self.height) == (net, width, height)
    }

    pub fn len(&self) -> usize {
        self.history.iter().map(Buffer::len).sum::<usize>() + self.channels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The frame `back` before the newest (0 is the newest), or the oldest there is.
    fn frame(&self, back: usize) -> &Buffer {
        let back = back.min(self.held.max(1) - 1);
        &self.history[(self.newest + 3 - back) % 3]
    }
}

pub struct Upscaler {
    net: UpscaleNet,
    unshuffle: u32,
    network: Network,
    luma: Pipeline,
    pack: Pipeline,
    out: Pipeline,
}

/// A packed RGB picture: 8 bits a colour (RGBA) or 10 (RGB10A2).
pub struct Picture<'a> {
    pub buffer: &'a Buffer,
    pub width: u32,
    pub height: u32,
    pub pitch: usize,
    pub ten_bit: bool,
}

impl Upscaler {
    /// The network, set up once.
    pub fn get(net: UpscaleNet) -> Result<&'static Upscaler> {
        static U: [OnceLock<Result<Upscaler, String>>; 2] = [OnceLock::new(), OnceLock::new()];
        U[net as usize]
            .get_or_init(|| Self::new(net).map_err(|e| format!("{e:#}")))
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    fn new(net: UpscaleNet) -> Result<Self> {
        let metal = Metal::get()?;
        let header = net.header();
        let unshuffle = weights::defined(header, "UPSCALE_UNSHUFFLE").ok_or_else(|| anyhow!("no UPSCALE_UNSHUFFLE"))?;
        let network = Network::new(metal, &Net::parse(header, "UPSCALE")?)?;
        let side = 2 * unshuffle;
        ensure!(network.out_channels() == (side * side).max(8), "the last layer's channels don't fit the unshuffle");
        Ok(Self {
            net,
            unshuffle: unshuffle as u32,
            network,
            luma: metal.pipeline("upscale_luma")?,
            pack: metal.pipeline("upscale_pack")?,
            out: metal.pipeline("upscale_out")?,
        })
    }

    /// Buffers for `width` x `height` pictures.
    pub fn buffers(&self, width: u32, height: u32) -> Result<UpscaleBuffers> {
        let metal = Metal::get()?;
        let luma = width as usize * height as usize * 2;
        let (w2, h2) = (width.div_ceil(self.unshuffle), height.div_ceil(self.unshuffle));
        Ok(UpscaleBuffers {
            net: self.net,
            width,
            height,
            history: [metal.buffer(luma)?, metal.buffer(luma)?, metal.buffer(luma)?],
            newest: 0,
            held: 0,
            channels: self.network.channels(metal, w2, h2)?,
        })
    }

    /// `src` upscaled into `out` (twice its size, packed the same way), with `strength`
    /// (0 to 1) of the network's change on a bicubic upscale.
    pub fn apply(
        &self,
        batch: &mut Batch,
        src: &Picture,
        out: &Picture,
        bufs: &mut UpscaleBuffers,
        strength: f32,
        step: Step,
    ) -> Result<()> {
        ensure!(bufs.fits(self.net, src.width, src.height), "the upscaler's buffers are for another size");
        ensure!(
            (out.width, out.height) == (src.width * 2, src.height * 2) && out.ten_bit == src.ten_bit,
            "the upscaler writes a picture twice the size, packed the same way"
        );
        ensure!(src.buffer.len() >= src.pitch * src.height as usize, "the picture's buffer is too small");
        ensure!(out.buffer.len() >= out.pitch * out.height as usize, "the output's buffer is too small");
        if step != Step::Same || bufs.held == 0 {
            if step == Step::Next && bufs.held > 0 {
                bufs.newest = (bufs.newest + 1) % 3;
                bufs.held = (bufs.held + 1).min(3);
            } else {
                bufs.held = 1;
            }
        }
        let c = &bufs.channels;
        let (y0, y1, y2) = (bufs.frame(2), bufs.frame(1), bufs.frame(0));
        let args = Args::new()
            .ptr(src.buffer)
            .i32(src.pitch as i32)
            .i32(src.width as i32)
            .i32(src.height as i32)
            .i32(i32::from(src.ten_bit))
            .ptr(y0)
            .ptr(y1)
            .ptr(y2)
            .i32(c.w2 as i32)
            .i32(c.h2 as i32)
            .i32(c.pitch() as i32)
            .f32(strength.clamp(0.0, 1.0))
            .i32(self.unshuffle as i32)
            .i32(self.network.out_channels() as i32)
            .ptr(&c.input)
            .ptr(&c.out)
            .ptr(out.buffer)
            .i32(out.pitch as i32)
            .done();
        let (w, h) = (src.width, src.height);
        batch.dispatch(&self.luma, &args, w, h, &[(src.buffer, Use::Read), (y2, Use::Write)]);
        let history = [(y0, Use::Read), (y1, Use::Read), (y2, Use::Read), (&c.input, Use::Write)];
        batch.dispatch(&self.pack, &args, c.w2, c.h2, &history);
        self.network.run(batch, c);
        let uses = [(src.buffer, Use::Read), (&c.out, Use::Read), (out.buffer, Use::Write)];
        batch.dispatch(&self.out, &args, w * 2, h * 2, &uses);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::luma::LumaNet;
    use crate::weights::{f32_to_half, half_to_f32};

    /// A tiny pseudo-random number in [-0.5, 0.5).
    fn noise(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(2654435761).rotate_left(13).wrapping_mul(2246822519);
        (x >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    }

    /// The layers on the CPU, in floats, the channels rounded to half floats between them as
    /// the GPU's are.
    fn reference(net: &Net, input: &[f32], w2: usize, h2: usize) -> Vec<f32> {
        let mut x = input.to_vec();
        let mut first = Vec::new();
        for (li, l) in net.layers.iter().enumerate() {
            let last = li == net.layers.len() - 1;
            let src: Vec<f32> =
                if last && net.skip { x.iter().zip(&first).map(|(a, b)| a + b).collect() } else { x.clone() };
            let w: Vec<f32> = l.weights.iter().map(|&h| half_to_f32(h)).collect();
            let mut out = vec![0f32; w2 * h2 * l.co];
            let d = l.dilation as isize;
            for y in 0..h2 {
                for xx in 0..w2 {
                    for o in 0..l.co {
                        let mut s = l.bias[o];
                        for k in 0..9 {
                            let (sx, sy) = (xx as isize + (k % 3 - 1) * d, y as isize + (k / 3 - 1) * d);
                            if sx < 0 || sy < 0 || sx >= w2 as isize || sy >= h2 as isize {
                                continue;
                            }
                            let at = (sy as usize * w2 + sx as usize) * l.ci;
                            for i in 0..l.ci {
                                s += src[at + i] * w[(k as usize * l.ci + i) * l.co + o];
                            }
                        }
                        out[(y * w2 + xx) * l.co + o] = if l.relu { half_to_f32(f32_to_half(s.max(0.0))) } else { s };
                    }
                }
            }
            if li == 0 {
                first = out.clone();
            }
            x = out;
        }
        x
    }

    #[test]
    fn the_network_matches_the_cpu() {
        let m = Metal::get().unwrap();
        let nets = [
            ("Half", Net::parse(UpscaleNet::Half.header(), "UPSCALE").unwrap(), 12),
            ("Full", Net::parse(UpscaleNet::Full.header(), "UPSCALE").unwrap(), 3),
            ("Denoise", LumaNet::Denoise.parse().unwrap(), 12),
            ("Deblur", LumaNet::Deblur.parse().unwrap(), 12),
            ("Skin", LumaNet::Skin.parse().unwrap(), 1),
        ];
        for (net, parsed, real) in nets {
            let n = Network::new(m, &parsed).unwrap();
            // Not a multiple of 8 or 32 across, so the right edge's partial blocks run.
            let (w2, h2) = (45usize, 19usize);
            let mut c = n.channels(m, w2 as u32, h2 as u32).unwrap();
            let mut input = vec![0f32; w2 * h2 * 16];
            for (i, v) in input.iter_mut().enumerate() {
                if i % 16 < real {
                    *v = half_to_f32(f32_to_half(noise(i)));
                }
            }
            let pw = c.pitch() as usize;
            let p = crate::nn::PAD as usize;
            let bytes = c.input.bytes_mut();
            for y in 0..h2 {
                for x in 0..w2 {
                    for ch in 0..16 {
                        let at = (((y + p) * pw + x + p) * 16 + ch) * 2;
                        bytes[at..at + 2].copy_from_slice(&f32_to_half(input[(y * w2 + x) * 16 + ch]).to_ne_bytes());
                    }
                }
            }
            let mut b = m.batch().unwrap();
            n.run(&mut b, &c);
            b.finish().unwrap();
            let want = reference(&parsed, &input, w2, h2);
            let co = n.out_channels();
            let got = c.out.bytes();
            let (mut worst, mut biggest) = (0f32, 0f32);
            for y in 0..h2 {
                for x in 0..w2 {
                    for ch in 0..co {
                        let at = (((y + p) * pw + x + p) * co + ch) * 4;
                        let g = f32::from_ne_bytes(got[at..at + 4].try_into().unwrap());
                        worst = worst.max((g - want[(y * w2 + x) * co + ch]).abs());
                        biggest = biggest.max(want[(y * w2 + x) * co + ch].abs());
                    }
                }
            }
            // The border's still zero.
            let at = ((p * pw + p + w2) * co) * 4;
            assert_eq!(&got[at..at + 4], &[0; 4]);
            println!("{net}: worst difference {worst}, of outputs up to {biggest}");
            assert!(biggest > 0.01, "{net}: the outputs are all near zero");
            assert!(worst < 0.02, "{net}: worst difference {worst}");
        }
    }

    /// cargo test -p sharpsight-metal --release -- --ignored --nocapture upscale_speed
    #[test]
    #[ignore]
    fn upscale_speed() {
        let m = Metal::get().unwrap();
        for net in [UpscaleNet::Half, UpscaleNet::Full] {
            let up = Upscaler::get(net).unwrap();
            for (w, h) in [(1280u32, 720u32), (1920, 1080)] {
                let src = m.buffer((w * h * 4) as usize).unwrap();
                let out = m.buffer((w * h * 16) as usize).unwrap();
                let mut bufs = up.buffers(w, h).unwrap();
                let s = Picture { buffer: &src, width: w, height: h, pitch: (w * 4) as usize, ten_bit: false };
                let o = Picture { buffer: &out, width: w * 2, height: h * 2, pitch: (w * 8) as usize, ten_bit: false };
                let mut times = Vec::new();
                for i in 0..30 {
                    let mut b = m.batch().unwrap();
                    up.apply(&mut b, &s, &o, &mut bufs, 1.0, if i == 0 { Step::Restart } else { Step::Next }).unwrap();
                    times.push(b.finish().unwrap());
                }
                times.sort_by(f32::total_cmp);
                println!("{net:?} {w}x{h}: median {:.2} ms, best {:.2} ms", times[15], times[0]);
            }
        }
    }
}
