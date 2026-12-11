//! The trained networks' weights, read from the headers the CUDA kernels are built with
//! (`ss-cuda/kernels/*_nn.h`, written by the training scripts) and laid out for Metal.
//!
//! The headers hold each 3x3 layer's weights as NVIDIA's tensor cores take them: for tap
//! `k`, input channels `ks * 8..+8` and output channels `nt * 8..+8`, 32 words, one a
//! thread (lane `g * 4 + t`), each two half floats: input channels `ks * 8 + t * 2` and
//! `+ 1`, output channel `nt * 8 + g` (the B operand of `mma.m16n8k8`). Metal's 8x8 SIMD
//! group matrices load from plain rows instead, so they're laid out again as
//! `[tap][input channel][output channel]`.

use anyhow::{Context, Result, bail, ensure};

/// A 3x3 layer: `ci` channels in, `co` out (both multiples of 8, padded as the header
/// says), dilated by `dilation`.
#[derive(Debug, Clone)]
pub struct Layer {
    pub ci: usize,
    pub co: usize,
    pub dilation: u32,
    /// ReLU, and half floats out; otherwise floats as they are (the last layer).
    pub relu: bool,
    /// Half floats' bits, `[tap][ci][co]`.
    pub weights: Vec<u16>,
    /// `co` floats.
    pub bias: Vec<f32>,
}

/// A network's layers in the order they run: the first, the middle ones (each reading
/// the one before's output), the last.
#[derive(Debug, Clone)]
pub struct Net {
    pub layers: Vec<Layer>,
    /// The first layer's output's added to the last's input.
    pub skip: bool,
}

/// The number `#define {name} n` in `header`.
pub fn defined(header: &str, name: &str) -> Option<usize> {
    header.lines().find_map(|l| l.strip_prefix("#define ")?.strip_prefix(name)?.strip_prefix(' ')?.trim().parse().ok())
}

/// The body of the array `name` (`... name[n] = {body};`).
fn array<'a>(header: &'a str, name: &str) -> Result<&'a str> {
    let line = header
        .lines()
        .find(|l| l.split_whitespace().any(|w| w.strip_prefix(name).is_some_and(|r| r.starts_with('['))))
        .with_context(|| format!("no array {name}"))?;
    let body = line.split_once('{').and_then(|(_, b)| b.rsplit_once('}')).map(|(b, _)| b);
    body.with_context(|| format!("array {name} isn't on one line"))
}

fn words(header: &str, name: &str) -> Result<Vec<u32>> {
    array(header, name)?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            let h = s.trim_end_matches('u').trim_start_matches("0x");
            u32::from_str_radix(h, 16).with_context(|| format!("{name}: {s}"))
        })
        .collect()
}

fn floats(header: &str, name: &str) -> Result<Vec<f32>> {
    array(header, name)?
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('f').parse().with_context(|| format!("{name}: {s}")))
        .collect()
}

/// Layer `i`'s channels as the header pads them (`// layer i: a -> b (as CI -> CO)`).
fn channels(header: &str, i: usize) -> Result<(usize, usize)> {
    let tag = format!("// layer {i}: ");
    let line = header.lines().find(|l| l.starts_with(&tag)).with_context(|| format!("no layer {i}"))?;
    let (_, padded) = line.split_once("(as ").context("layer line")?;
    let (ci, co) = padded.trim_end_matches(')').split_once(" -> ").context("layer line")?;
    Ok((ci.trim().parse()?, co.trim().parse()?))
}

/// The tensor cores' layout of a `ci` -> `co` layer's weights as `[tap][ci][co]`.
pub fn unshuffle(words: &[u32], ci: usize, co: usize) -> Result<Vec<u16>> {
    let (ks_n, nt_n) = (ci / 8, co / 8);
    ensure!(ci.is_multiple_of(8) && co.is_multiple_of(8), "channels {ci} -> {co} aren't multiples of 8");
    ensure!(words.len() == 9 * ks_n * nt_n * 32, "{} words for a {ci} -> {co} layer", words.len());
    let mut out = vec![0u16; 9 * ci * co];
    for k in 0..9 {
        for ks in 0..ks_n {
            for nt in 0..nt_n {
                for lane in 0..32 {
                    let w = words[((k * ks_n + ks) * nt_n + nt) * 32 + lane];
                    let (g, t) = (lane / 4, lane % 4);
                    let (i, o) = (ks * 8 + t * 2, nt * 8 + g);
                    out[(k * ci + i) * co + o] = w as u16;
                    out[(k * ci + i + 1) * co + o] = (w >> 16) as u16;
                }
            }
        }
    }
    Ok(out)
}

/// A half float's bits as a float.
pub fn half_to_f32(h: u16) -> f32 {
    let (e, m) = (((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = match e {
        0 => m * 2f32.powi(-24),
        31 if m == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    };
    if h >> 15 == 1 { -v } else { v }
}

/// A float as the nearest half float's bits (ties to even; past the range, infinity).
pub fn f32_to_half(v: f32) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = v.abs();
    if a.is_nan() {
        return 0x7e00;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    // In units of the smallest subnormal (2^-24) below 2^-14, else of the exponent's step.
    let e = if a < 2f32.powi(-14) { -14 } else { a.log2().floor() as i32 };
    let step = 2f32.powi(e.max(-14) - 10);
    let q = (a / step).round_ties_even() as u32;
    let bits = if e < -14 || (e == -14 && q < 1024) {
        q // subnormal (or 1024: the smallest normal, which the formula below gives too)
    } else {
        // q is 1024..=2048 here; 2048 rolls over to the next exponent.
        (((e + 15) as u32) << 10) + (q - 1024)
    };
    sign | bits as u16
}

/// Winograd F(2x2, 3x3)'s weights for a layer (`[tap][ci][co]` half floats): U = G g Gᵀ
/// for each input and output channel, worked in floats, as `[element][ci][co]` half
/// floats (16 elements, ey * 4 + ex).
pub fn winograd(weights: &[u16], ci: usize, co: usize) -> Vec<u16> {
    const G: [[f32; 3]; 4] = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]];
    let mut u = vec![0u16; 16 * ci * co];
    for i in 0..ci {
        for o in 0..co {
            let g = |ky: usize, kx: usize| half_to_f32(weights[((ky * 3 + kx) * ci + i) * co + o]);
            for ey in 0..4 {
                for ex in 0..4 {
                    let mut v = 0.0;
                    for (ky, gy) in G[ey].iter().enumerate() {
                        for (kx, gx) in G[ex].iter().enumerate() {
                            v += gy * gx * g(ky, kx);
                        }
                    }
                    u[((ey * 4 + ex) * ci + i) * co + o] = f32_to_half(v);
                }
            }
        }
    }
    u
}

impl Net {
    /// The network in `header`, whose names start `prefix` (`UPSCALE`, `DEBLUR`).
    pub fn parse(header: &str, prefix: &str) -> Result<Self> {
        let layer = |i: usize, dilation: u32, relu: bool| -> Result<Layer> {
            let (ci, co) = channels(header, i)?;
            let weights = unshuffle(&words(header, &format!("{prefix}_W{i}"))?, ci, co)?;
            let bias = floats(header, &format!("{prefix}_B{i}"))?;
            ensure!(bias.len() == co, "layer {i}: {} biases for {co} channels", bias.len());
            Ok(Layer { ci, co, dilation, relu, weights, bias })
        };
        let mids_line = header
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {prefix}_MIDS(X) ")))
            .with_context(|| format!("no {prefix}_MIDS"))?;
        let mut layers = vec![layer(0, 1, true)?];
        // X(i, dilation, layer)
        for x in mids_line.split("X(").skip(1) {
            let n: Vec<usize> =
                x.trim().trim_end_matches(')').split(',').map(|v| v.trim().parse()).collect::<Result<_, _>>()?;
            let [_, dilation, l] = n[..] else { bail!("{prefix}_MIDS: X({x}") };
            layers.push(layer(l, dilation as u32, true)?);
        }
        let last = header
            .lines()
            .find_map(|l| l.strip_prefix(&format!("#define {prefix}_WLAST {prefix}_W"))?.trim().parse().ok())
            .with_context(|| format!("no {prefix}_WLAST"))?;
        layers.push(layer(last, 1, false)?);
        for w in layers.windows(2) {
            ensure!(w[0].co == w[1].ci, "layers of {} then {} channels", w[0].co, w[1].ci);
        }
        Ok(Self { layers, skip: defined(header, &format!("{prefix}_SKIP")).is_some_and(|s| s != 0) })
    }

    /// Skin texture's network (`skin_nn.h`): five 3x3 layers of floats, 1 -> 16 -> 16 ->
    /// 16 -> 16 -> 1, dilated by `SKIN_DIL`, laid out as the others (the input padded to 16
    /// channels, the luma in the first; the output to 8).
    pub fn skin(header: &str) -> Result<Self> {
        let dil: Vec<u32> = header
            .lines()
            .find_map(|l| l.strip_prefix("#define SKIN_DIL "))
            .context("no SKIN_DIL")?
            .trim()
            .trim_matches(|c| c == '{' || c == '}')
            .split(',')
            .map(|v| v.trim().parse())
            .collect::<Result<_, _>>()?;
        ensure!(dil.len() == 5, "skin texture has {} layers, not 5", dil.len());
        // Its arrays are [co][ci][tap]; (ci, co) as it has them, and as they're padded.
        let shapes = [(1, 16, 16, 16), (16, 16, 16, 16), (16, 16, 16, 16), (16, 16, 16, 16), (16, 1, 16, 8)];
        let layers = shapes
            .iter()
            .enumerate()
            .map(|(i, &(ci, co, pci, pco))| {
                let w = floats(header, &format!("SKIN_W{i}"))?;
                let b = floats(header, &format!("SKIN_B{i}"))?;
                ensure!(
                    w.len() == co * ci * 9 && b.len() == co,
                    "skin layer {i}: {} weights, {} biases",
                    w.len(),
                    b.len()
                );
                let mut weights = vec![0u16; 9 * pci * pco];
                for o in 0..co {
                    for c in 0..ci {
                        for k in 0..9 {
                            weights[(k * pci + c) * pco + o] = f32_to_half(w[(o * ci + c) * 9 + k]);
                        }
                    }
                }
                let mut bias = b;
                bias.resize(pco, 0.0);
                Ok(Layer { ci: pci, co: pco, dilation: dil[i], relu: i < 4, weights, bias })
            })
            .collect::<Result<_>>()?;
        Ok(Self { layers, skip: false })
    }

    /// The widest the middle layers are.
    pub fn width(&self) -> usize {
        self.layers.iter().map(|l| l.co).max().unwrap_or(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_floats_round_trip() {
        for h in (0..0x7c00u16).chain(0x8000..0xfc00) {
            assert_eq!(f32_to_half(half_to_f32(h)), h, "{h:#06x}");
        }
        assert_eq!(f32_to_half(1.0 + 1.0 / 2048.0), 0x3c00); // a tie, to even
        assert_eq!(f32_to_half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f32_to_half(1e6), 0x7c00);
    }

    /// Winograd's weights give the direct convolution's outputs, for one input and output
    /// channel: a 4x4 input's 2x2 outputs.
    #[test]
    fn winograd_weights_convolve() {
        let w: Vec<u16> = (0..9).map(|k| f32_to_half(0.1 * k as f32 - 0.3)).collect();
        let u: Vec<f32> = winograd(&w, 1, 1).into_iter().map(half_to_f32).collect();
        let d: Vec<f32> = (0..16).map(|i| ((i * 7) % 5) as f32 - 2.0).collect();
        const BT: [[f32; 4]; 4] =
            [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, -1.0, 1.0, 0.0], [0.0, 1.0, 0.0, -1.0]];
        const AT: [[f32; 4]; 2] = [[1.0, 1.0, 1.0, 0.0], [0.0, 1.0, -1.0, -1.0]];
        for oy in 0..2 {
            for ox in 0..2 {
                let mut direct = 0.0;
                for k in 0..9 {
                    direct += half_to_f32(w[k]) * d[(oy + k / 3) * 4 + ox + k % 3];
                }
                let mut wino = 0.0;
                for ey in 0..4 {
                    for ex in 0..4 {
                        let mut v = 0.0;
                        for iy in 0..4 {
                            for ix in 0..4 {
                                v += BT[ey][iy] * BT[ex][ix] * d[iy * 4 + ix];
                            }
                        }
                        wino += AT[oy][ey] * AT[ox][ex] * v * u[ey * 4 + ex];
                    }
                }
                assert!((direct - wino).abs() < 0.01, "({oy}, {ox}): {direct} against {wino}");
            }
        }
    }

    const HALF: &str = include_str!("../../ss-cuda/kernels/upscale_nn.h");
    const FULL: &str = include_str!("../../ss-cuda/kernels/upscale_full_nn.h");

    #[test]
    fn the_upscalers_parse() {
        let n = Net::parse(HALF, "UPSCALE").unwrap();
        assert_eq!((n.layers[0].ci, n.layers[0].co), (16, 48));
        assert_eq!(n.layers.last().unwrap().co, 16);
        assert!(!n.layers.last().unwrap().relu);
        let f = Net::parse(FULL, "UPSCALE").unwrap();
        assert_eq!(f.layers.len(), 9);
        assert_eq!(f.layers.iter().map(|l| l.dilation).collect::<Vec<_>>(), [1, 1, 2, 4, 8, 4, 2, 1, 1]);
    }

    /// The padding the header declares ("3 -> 32 (as 16 -> 32)") is where the weights are
    /// zero after unshuffling, which only holds if the layout's read right.
    #[test]
    fn padded_channels_are_zero() {
        for (h, real_in) in [(HALF, 12), (FULL, 3)] {
            let l = &Net::parse(h, "UPSCALE").unwrap().layers[0];
            for k in 0..9 {
                for i in 0..l.ci {
                    let row = &l.weights[(k * l.ci + i) * l.co..][..l.co];
                    assert_eq!(row.iter().all(|&w| w == 0), i >= real_in, "tap {k} channel {i}");
                }
            }
        }
        // The last layers' padded outputs too (4 real of 8 for the full one).
        let l = Net::parse(FULL, "UPSCALE").unwrap().layers.pop().unwrap();
        for k in 0..9 {
            for i in 0..l.ci {
                let row = &l.weights[(k * l.ci + i) * l.co..][..l.co];
                assert!(row[4..].iter().all(|&w| w == 0));
            }
        }
    }
}
