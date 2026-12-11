//! The networks that change the video's luma before it's converted (`shaders/luma.metal`;
//! ss-cuda's deblur.rs and skin.rs): denoising, motion deblur and skin texture. Each writes
//! a new luma plane in the source's format; chroma's left as it is.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};

use crate::metal::{Args, Batch, Buffer, Metal, Pipeline, Use};
use crate::nn::{Channels, Network, Step};
use crate::weights::Net;

/// Which network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LumaNet {
    /// Noise and grain, from the frame and the two before it, at half size.
    Denoise,
    /// A long shutter's smear, the same way.
    Deblur,
    /// Texture back on skin, from the frame alone, where its colour is a skin tone.
    Skin,
}

impl LumaNet {
    pub(crate) fn parse(self) -> Result<Net> {
        match self {
            Self::Denoise => Net::parse(include_str!("../../ss-cuda/kernels/denoise_nn.h"), "DEBLUR"),
            Self::Deblur => Net::parse(include_str!("../../ss-cuda/kernels/deblur_nn.h"), "DEBLUR"),
            Self::Skin => Net::skin(include_str!("../../ss-cuda/kernels/skin_nn.h")),
        }
    }

    /// Samples a side each grid sample takes; frames seen; the output's scale.
    fn shape(self) -> (u32, u32, f32) {
        match self {
            Self::Denoise | Self::Deblur => (2, 3, 0.125),
            Self::Skin => (1, 1, 1.0 / 16.0),
        }
    }
}

/// A plane in Metal's memory.
#[derive(Clone, Copy)]
pub struct Plane<'a> {
    pub buffer: &'a Buffer,
    pub pitch: usize,
}

/// A decoded picture's planes, as the networks read them.
pub struct LumaPicture<'a> {
    pub y: Plane<'a>,
    /// U, or interleaved UV pairs.
    pub u: Plane<'a>,
    pub v: Option<Plane<'a>>,
    pub width: u32,
    pub height: u32,
    /// Bytes a sample: 1, or 2.
    pub bytes: u32,
    pub bits: u32,
    /// High-depth samples are in the top bits (P010).
    pub msb_aligned: bool,
    pub full_range: bool,
    pub chroma_shift: (u32, u32),
    pub interleaved: bool,
}

/// The memory a picture's size needs: the frames before (their luma), the network's
/// channels, and the luma written.
pub struct LumaBuffers {
    net: LumaNet,
    width: u32,
    height: u32,
    bytes: u32,
    history: Vec<Buffer>,
    newest: usize,
    /// Frames in `history` that are this run's (0 to 3).
    held: usize,
    channels: Channels,
    out: Buffer,
}

impl LumaBuffers {
    pub fn fits(&self, net: LumaNet, pic: &LumaPicture) -> bool {
        (self.net, self.width, self.height, self.bytes) == (net, pic.width, pic.height, pic.bytes)
    }

    /// The luma written (rows packed).
    pub fn out(&self) -> Plane<'_> {
        Plane { buffer: &self.out, pitch: (self.width * self.bytes) as usize }
    }

    pub fn len(&self) -> usize {
        self.history.iter().map(Buffer::len).sum::<usize>() + self.channels.len() + self.out.len()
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

pub struct LumaFilter {
    net: LumaNet,
    network: Network,
    keep: Pipeline,
    pack: Pipeline,
    out: Pipeline,
}

impl LumaFilter {
    /// The network, set up once.
    pub fn get(net: LumaNet) -> Result<&'static LumaFilter> {
        static F: [OnceLock<Result<LumaFilter, String>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
        F[net as usize]
            .get_or_init(|| Self::new(net).map_err(|e| format!("{e:#}")))
            .as_ref()
            .map_err(|e| anyhow!("{e}"))
    }

    fn new(net: LumaNet) -> Result<Self> {
        let metal = Metal::get()?;
        let network = Network::new(metal, &net.parse()?)?;
        let (u, _, _) = net.shape();
        ensure!(network.out_channels() >= (u * u) as usize, "the last layer's channels don't fit the unshuffle");
        Ok(Self {
            net,
            network,
            keep: metal.pipeline("luma_keep")?,
            pack: metal.pipeline("luma_pack")?,
            out: metal.pipeline("luma_out")?,
        })
    }

    /// Buffers for pictures like `pic`.
    pub fn buffers(&self, pic: &LumaPicture) -> Result<LumaBuffers> {
        let metal = Metal::get()?;
        let (u, frames, _) = self.net.shape();
        let plane = (pic.width * pic.bytes) as usize * pic.height as usize;
        let history = if frames > 1 { (0..3).map(|_| metal.buffer(plane)).collect::<Result<_>>()? } else { Vec::new() };
        Ok(LumaBuffers {
            net: self.net,
            width: pic.width,
            height: pic.height,
            bytes: pic.bytes,
            history,
            newest: 0,
            held: 0,
            channels: self.network.channels(metal, pic.width.div_ceil(u), pic.height.div_ceil(u))?,
            out: metal.buffer(plane)?,
        })
    }

    /// `pic`'s luma with `strength` (0 to 1) of the network's change, written to `bufs.out()`
    /// (the frames before are kept in `bufs`; `step` says how this one follows them).
    pub fn apply(
        &self,
        batch: &mut Batch,
        pic: &LumaPicture,
        bufs: &mut LumaBuffers,
        strength: f32,
        step: Step,
    ) -> Result<()> {
        ensure!(bufs.fits(self.net, pic), "the {:?} network's buffers are for another size", self.net);
        ensure!(pic.y.buffer.len() >= pic.y.pitch * pic.height as usize, "the luma's buffer is too small");
        let (unshuffle, frames, scale) = self.net.shape();
        let mut keep = None;
        if frames > 1 && (step != Step::Same || bufs.held == 0) {
            if step == Step::Next && bufs.held > 0 {
                bufs.newest = (bufs.newest + 1) % 3;
                bufs.held = (bufs.held + 1).min(3);
            } else {
                bufs.held = 1;
            }
            keep = Some(&bufs.history[bufs.newest]);
        }
        let (y0, p0, y1, p1) = if frames > 1 {
            let row = (pic.width * pic.bytes) as usize;
            (bufs.frame(2), row, bufs.frame(1), row)
        } else {
            (pic.y.buffer, pic.y.pitch, pic.y.buffer, pic.y.pitch)
        };
        let c = &bufs.channels;
        let container = pic.bytes * 8;
        let skin = self.net == LumaNet::Skin;
        let args = Args::new()
            .ptr(y0)
            .ptr(y1)
            .ptr(pic.y.buffer)
            .i32(p0 as i32)
            .i32(p1 as i32)
            .i32(pic.y.pitch as i32)
            .i32(pic.width as i32)
            .i32(pic.height as i32)
            .i32(c.w2 as i32)
            .i32(c.h2 as i32)
            .i32(c.pitch() as i32)
            .i32(pic.bytes as i32)
            .i32(((1u32 << pic.bits) - 1) as i32)
            .i32(if pic.msb_aligned { (container - pic.bits) as i32 } else { 0 })
            .i32(i32::from(pic.full_range))
            .f32(strength.clamp(0.0, 1.0))
            .i32(unshuffle as i32)
            .i32(frames as i32)
            .i32(self.network.out_channels() as i32)
            .f32(scale)
            .ptr_or_null(skin.then_some(pic.u.buffer))
            .ptr_or_null(if skin { pic.v.map(|v| v.buffer) } else { None })
            .i32(pic.u.pitch as i32)
            .i32(pic.chroma_shift.0 as i32)
            .i32(pic.chroma_shift.1 as i32)
            .i32(i32::from(pic.interleaved))
            .ptr(&c.input)
            .ptr(&c.out)
            .ptr(&bufs.out)
            .i32((pic.width * pic.bytes) as i32)
            .ptr_or_null(keep)
            .done();
        let (w, h) = (pic.width, pic.height);
        if let Some(k) = keep {
            batch.dispatch(&self.keep, &args, w, h, &[(pic.y.buffer, Use::Read), (k, Use::Write)]);
        }
        let uses = [(y0, Use::Read), (y1, Use::Read), (pic.y.buffer, Use::Read), (&c.input, Use::Write)];
        batch.dispatch(&self.pack, &args, c.w2, c.h2, &uses);
        self.network.run(batch, c);
        let mut uses = vec![(pic.y.buffer, Use::Read), (&c.out, Use::Read), (&bufs.out, Use::Write)];
        if skin {
            uses.push((pic.u.buffer, Use::Read));
            if let Some(v) = pic.v {
                uses.push((v.buffer, Use::Read));
            }
        }
        batch.dispatch(&self.out, &args, w, h, &uses);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One 1080p frame through each, as the player runs them.
    /// cargo test -p sharpsight-metal --release -- --ignored --nocapture luma_speed
    #[test]
    #[ignore]
    fn luma_speed() {
        let m = Metal::get().unwrap();
        let (w, h) = (1920u32, 1080u32);
        let mut y = m.buffer((w * h) as usize).unwrap();
        let mut uv = m.buffer((w * h / 2) as usize).unwrap();
        // A skin tone everywhere, so skin texture works the whole picture.
        y.bytes_mut().fill(140);
        for p in uv.bytes_mut().chunks_mut(2) {
            p.copy_from_slice(&[110, 150]);
        }
        let pic = LumaPicture {
            y: Plane { buffer: &y, pitch: w as usize },
            u: Plane { buffer: &uv, pitch: w as usize },
            v: None,
            width: w,
            height: h,
            bytes: 1,
            bits: 8,
            msb_aligned: false,
            full_range: false,
            chroma_shift: (1, 1),
            interleaved: true,
        };
        for net in [LumaNet::Denoise, LumaNet::Deblur, LumaNet::Skin] {
            let f = LumaFilter::get(net).unwrap();
            let mut bufs = f.buffers(&pic).unwrap();
            let mut t = Vec::new();
            for i in 0..30 {
                let mut b = m.batch().unwrap();
                f.apply(&mut b, &pic, &mut bufs, 1.0, if i == 0 { Step::Restart } else { Step::Next }).unwrap();
                t.push(b.finish().unwrap());
            }
            t.sort_by(f32::total_cmp);
            println!("{net:?} {w}x{h}: median {:.2} ms", t[15]);
        }
    }
}
