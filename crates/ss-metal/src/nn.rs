//! The trained networks' layers on Metal (`shaders/nnconv.metal`).

use anyhow::{Result, ensure};

use crate::metal::{Args, Batch, Buffer, Metal, Pipeline, Use, tuned};
use crate::weights::{Net, winograd};

/// The zero border round channel buffers (`NN_PAD` in nnconv.metal): twice the most a
/// layer's dilated by (Winograd's tiles read 2d past their first output).
pub const PAD: u32 = 16;

/// How a frame follows the last one a network saw (for those that see the frames before).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// The one after: the frames before it are the last two.
    Next,
    /// The same one again (paused, or redrawn).
    Same,
    /// Anything else (a seek): it starts again from this one.
    Restart,
}

/// A layer ready to run.
struct Layer {
    pipeline: Pipeline,
    weights: Buffer,
    bias: Buffer,
    dilation: u32,
    /// Winograd's kernel and weights (`nn_wino`), for the middle layers.
    wino: Option<(Pipeline, Buffer)>,
}

/// A network's weights in Metal's memory, and its layers' kernels.
pub struct Network {
    layers: Vec<Layer>,
    skip: bool,
    width: usize,
    out_channels: usize,
}

/// The channel buffers a network runs in, for a grid's size.
pub struct Channels {
    pub w2: u32,
    pub h2: u32,
    /// Its first layer's input (16 channels).
    pub input: Buffer,
    f: Buffer,
    a: Buffer,
    b: Buffer,
    /// The last layer's output (floats).
    pub out: Buffer,
}

impl Channels {
    /// A buffer's rows, in pixels.
    pub fn pitch(&self) -> u32 {
        self.w2 + 2 * PAD
    }

    pub fn len(&self) -> usize {
        [&self.input, &self.f, &self.a, &self.b, &self.out].iter().map(|b| b.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Network {
    pub fn new(metal: &Metal, net: &Net) -> Result<Self> {
        let layers = net
            .layers
            .iter()
            .map(|l| {
                ensure!(2 * l.dilation <= PAD, "a layer dilated by {}, more than the border allows", l.dilation);
                // SHARPSIGHT_METAL_TUNE="NN_DIRECT=1" keeps all the layers direct. (16-wide
                // layers stay direct: there's no Winograd kernel for them.)
                let wino = if l.ci == l.co && l.ci >= 32 && l.relu && tuned("NN_DIRECT").is_none() {
                    let u: Vec<u8> = winograd(&l.weights, l.ci, l.co).iter().flat_map(|w| w.to_ne_bytes()).collect();
                    Some((metal.pipeline(&format!("nn_wino_{}", l.ci))?, metal.buffer_with(&u)?))
                } else {
                    None
                };
                let name = format!("nn_conv_{}_{}{}", l.ci, l.co, if l.relu { "" } else { "_out" });
                let weights: Vec<u8> = l.weights.iter().flat_map(|w| w.to_ne_bytes()).collect();
                let bias: Vec<u8> = (0..8).flat_map(|_| l.bias.iter().flat_map(|b| b.to_ne_bytes())).collect();
                Ok(Layer {
                    pipeline: metal.pipeline(&name)?,
                    weights: metal.buffer_with(&weights)?,
                    bias: metal.buffer_with(&bias)?,
                    dilation: l.dilation,
                    wino,
                })
            })
            .collect::<Result<_>>()?;
        ensure!(net.layers[0].ci == 16, "the first layer takes 16 channels");
        Ok(Self { layers, skip: net.skip, width: net.width(), out_channels: net.layers.last().expect("layers").co })
    }

    /// The last layer's channels.
    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// Buffers for a `w2` x `h2` grid (zeroed, which the borders must be).
    pub fn channels(&self, metal: &Metal, w2: u32, h2: u32) -> Result<Channels> {
        // Rows past the last for the right edge's reads (whose results aren't kept).
        let pixels = ((w2 + 2 * PAD) * (h2 + 2 * PAD) + 2 * row() + 2 * PAD) as usize;
        Ok(Channels {
            w2,
            h2,
            input: metal.buffer(pixels * 16 * 2)?,
            f: metal.buffer(pixels * self.width * 2)?,
            a: metal.buffer(pixels * self.width * 2)?,
            b: metal.buffer(pixels * self.width * 2)?,
            out: metal.buffer(pixels * self.out_channels * 4)?,
        })
    }

    /// The layers, from `c.input` to `c.out`: the first into f, the middle ones a to b and
    /// back (the first of them from f), the last from where they ended.
    pub fn run(&self, batch: &mut Batch, c: &Channels) {
        let n = self.layers.len();
        let mut src = &c.input;
        for (i, l) in self.layers.iter().enumerate() {
            let last = i == n - 1;
            let dst = if i == 0 {
                &c.f
            } else if last {
                &c.out
            } else if i % 2 == 1 {
                &c.a
            } else {
                &c.b
            };
            let add = (last && self.skip).then_some(&c.f);
            if let Some((pipeline, u)) = &l.wino {
                let d = l.dilation;
                let args = Args::new()
                    .ptr(src)
                    .ptr(dst)
                    .ptr(u)
                    .ptr(&l.bias)
                    .i32(c.w2 as i32)
                    .i32(c.h2 as i32)
                    .i32(c.pitch() as i32)
                    .i32(d as i32)
                    .done();
                let uses = [(src, Use::Read), (dst, Use::Write), (u, Use::Read), (&l.bias, Use::Read)];
                // 8 tiles of 2x2 (d apart) a threadgroup, at each of d x d offsets.
                let (bx, by) = (c.w2.div_ceil(2 * d), c.h2.div_ceil(2 * d));
                let wn = tuned("NN_WN").unwrap_or(2);
                let groups = (d * bx.div_ceil(8 * tuned("NN_WT").unwrap_or(1)), d * by);
                batch.dispatch_groups(pipeline, &args, groups, (self.width as u32 / 8 / wn * 32, 1), &uses);
                src = dst;
                continue;
            }
            let args = Args::new()
                .ptr(src)
                .ptr_or_null(add)
                .ptr(dst)
                .ptr(&l.weights)
                .ptr(&l.bias)
                .i32(c.w2 as i32)
                .i32(c.h2 as i32)
                .i32(c.pitch() as i32)
                .i32(l.dilation as i32)
                .done();
            let mut uses = vec![(src, Use::Read), (dst, Use::Write), (&l.weights, Use::Read), (&l.bias, Use::Read)];
            if let Some(a) = add {
                uses.push((a, Use::Read));
            }
            let groups = tuned("NN_GROUPS").unwrap_or(4);
            batch.dispatch_groups(
                &l.pipeline,
                &args,
                (c.w2.div_ceil(row()), c.h2.div_ceil(groups)),
                (32 * groups, 1),
                &uses,
            );
            src = dst;
        }
    }
}

/// A SIMD group's pixels along a row (`NN_ROW`).
fn row() -> u32 {
    tuned("NN_BLOCKS").unwrap_or(2) * 8
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Net;

    /// One middle layer, direct and Winograd, at each network's grid for 720p.
    /// cargo test -p sharpsight-metal --release -- --ignored --nocapture layer_speed
    #[test]
    #[ignore]
    fn layer_speed() {
        let m = Metal::get().unwrap();
        for (header, w2, h2) in [
            (include_str!("../../ss-cuda/kernels/upscale_nn.h"), 640u32, 360u32),
            (include_str!("../../ss-cuda/kernels/upscale_full_nn.h"), 1280, 720),
        ] {
            let net = Net::parse(header, "UPSCALE").unwrap();
            let full = Network::new(m, &net).unwrap();
            let c = full.channels(m, w2, h2).unwrap();
            for li in [1, 4] {
                for wino in [false, true] {
                    let src = &full.layers[li];
                    let one = Network {
                        layers: vec![Layer {
                            pipeline: src.pipeline.clone(),
                            weights: m.buffer_with(src.weights.bytes()).unwrap(),
                            bias: m.buffer_with(src.bias.bytes()).unwrap(),
                            dilation: src.dilation,
                            wino: if wino {
                                src.wino.as_ref().map(|(p, u)| (p.clone(), m.buffer_with(u.bytes()).unwrap()))
                            } else {
                                None
                            },
                        }],
                        skip: false,
                        width: full.width,
                        out_channels: full.width,
                    };
                    // Its input is f's layout; give it a's (any channels of the width do).
                    let cc = Channels {
                        w2,
                        h2,
                        input: m.buffer(c.a.len()).unwrap(),
                        f: m.buffer(c.f.len()).unwrap(),
                        a: m.buffer(16).unwrap(),
                        b: m.buffer(16).unwrap(),
                        out: m.buffer(16).unwrap(),
                    };
                    let mut t = Vec::new();
                    for _ in 0..20 {
                        let mut b = m.batch().unwrap();
                        one.run(&mut b, &cc);
                        t.push(b.finish().unwrap());
                    }
                    t.sort_by(f32::total_cmp);
                    println!(
                        "{w2}x{h2} {} -> {} dilation {}: {} {:.2} ms",
                        full.width,
                        full.width,
                        src.dilation,
                        if wino { "Winograd" } else { "direct" },
                        t[10]
                    );
                }
            }
        }
    }
}
