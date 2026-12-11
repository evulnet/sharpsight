# Research notes

What we've tried on Sharpsight's picture, how we measured it, and what we found: the
networks we trained, what NVIDIA's RTX Video does and doesn't do, and what's left open.
It's written so that someone else can pick the work up. Every script is in `scripts/`, and
every number here can be made again from free material.

## Ground rules

- **Data:** only material anyone can get: the Blender Foundation's open films (CC BY 3.0,
  © Blender Foundation, www.blender.org), mostly Tears of Steel's lossless 1080p frames
  (from Xiph), plus generated test clips. Every fifth shot is held out for testing,
  and no number here is from training data.
- **Make the damage, keep the original.** Each problem (interlacing, a phone's noise
  reduction, a long shutter, low resolution) is made from clean frames, so there's a
  ground truth to score against. The damage is drawn from a range for each run, so a
  network sees many cameras rather than one.
- **Score what's really there, not only how it looks.** Sharpening makes anything look
  more detailed. So besides how strong the detail is (per band, as a share of the
  original's: 1 is right), we score **match**, the correlation with the original's
  detail. Made-up detail scores high on strength and low on match. We also score
  flicker, how much the detail changes frame to frame against the original's, because a
  per-frame method can look right on a still and shimmer in motion. PSNR is there to
  catch damage, especially on still parts that nothing should touch.
- **Licences:** no GPL code, filters or weights. The well-known filters some of this follows
  (NNEDI3, EEDI, QTGMC) are GPL, so only their published ideas are used. FFmpeg is the LGPL
  build. NVIDIA's SDKs aren't redistributed.

## Deinterlacing (shipped)

Full notes are in [plan.md](plan.md), section 8, and the training is in
`scripts/deint-train/`. In short: cadence detection and inverse telecine for film, and a
motion-compensated, bwdif-style deinterlacer for video, with:

1. **Edge-directed filling** (rule-based, in the EEDI style) for moving diagonals.
2. **A spatial network:** a gated mixture of 16 linear experts over a 6×17 window, about
   4,400 weights.
3. **A temporal network** that also sees the fields either side, moved along the block
   motion (182 inputs). It learns where the motion vectors can be trusted. Generated
   moving gratings in training fixed the dashes that wrong vectors left on stripes.

On held-out film frames (luma PSNR): a vertical fill scores 32.44 dB, the spatial
network 34.21, and the temporal one 36.87. On generated clips it beats FFmpeg's bwdif,
yadif, w3fdif and estdif (see the tables in plan.md). A 1080i field takes about 6.6 ms.

**Lesson:** the neighbouring fields carry most of the missing information, and a network
can learn when to trust the motion better than hand-written checks can.

## Skin texture (shipped)

`scripts/texture-train/`, and `crates/ss-cuda/kernels/skin.cu` in the player.

**Problem:** a phone's noise reduction takes the fine texture off skin before the video is
encoded, so faces come out waxy. VSR makes it worse: it smooths what's left.

**Data:** Tears of Steel shots with faces (YuNet face detection). "Phone" versions use
LGPL FFmpeg denoisers as stand-ins for a phone's, drawn from a range: temporal
averaging, 3D FFT or non-local means. Then sharpening, then HEVC at a phone's bitrate.
Skin masks come from faces, skin-tone colour, and distance from strong edges.

**Network:** five 3×3 convolutional layers, 16 wide, dilations 1, 2, 4, 2, 1, on the luma
alone. That's about 7,000 weights, seeing 10 samples around. It's trained on:

- L1 against the clean frame everywhere, so it can't damage what's there;
- on skin, the strength of the detail in two fine bands, matched to the clean frame's,
  per direction. This is what pulls against the waxy look, where L1 alone gives up.
  Doing it per direction stopped the network making hatching on the encoder's block grid;
- frame-to-frame change matched to the clean frames', against flicker;
- a discriminator (used only in training), so the texture looks like pores and lines
  rather than an even grain.

Its input is only the picture, with no noise added, so the same skin, moved, gets the same
texture: it moves with the face rather than crawling. In the player it applies only where
the colour is a skin tone (a soft Cb/Cr/Y range).

**Results** (35 held-out runs, through the whole player with VSR Auto; skin only):

| | Texture (fine) | Match | Hatch | PSNR (all) |
|---|---|---|---|---|
| VSR alone | 0.431 | 0.234 | 1.227 | 37.10 |
| skin texture 1.0, then VSR | 0.772 | 0.156 | 1.138 | 37.22 |

Texture comes back most of the way to the original's strength. Match goes *down*,
honestly: the pores it makes are plausible, not the real ones, which are gone. PSNR
doesn't suffer.

**On the GPU:** the three 16→16 layers run on the tensor cores
(`mma.sync.m16n8k8`, fp16 in, fp32 sums), with channels kept as half floats between
passes. Blocks without skin skip the layers and are only copied. A 1920×800 frame takes
0.37 ms (with a third of it skin), and a 1080p frame that's all skin 0.84 ms, on an
RTX 5070 Ti. The first scalar version took 3.4 and 9.8 ms. Two lessons:

- weights read differently by each thread must be in `__device__` memory, not
  `__constant__`, which serialises divergent reads;
- each thread should keep its weight fragments in registers.

## Motion blur: what VSR's deblur does (measured)

`scripts/blur-train/`. Runs of Tears of Steel were blurred as a long shutter would:
in linear light, along each pixel's optical-flow path, over a third of a frame to a whole
frame more exposure, with camera shake in half the runs, then HEVC at a phone's bitrate.
We then exported them through Sharpsight with RTX Video's own deblur ("Restore: Deblur")
at each level. Scores are on 32 held-out runs: sharpness and match where it moves, PSNR
where it moves and where it's still.

| | Sharp (fine) | Match | PSNR moving | PSNR still | PSNR all |
|---|---|---|---|---|---|
| blurred input | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |
| VSR off | 0.356 | 0.666 | 28.82 | 45.24 | 29.71 |
| VSR Auto | 0.403 | 0.659 | 28.79 | 40.89 | 29.66 |
| VSR deblur Low | 0.696 | 0.634 | 28.51 | 36.19 | 29.24 |
| VSR deblur Medium | 0.742 | 0.596 | 28.14 | 36.34 | 28.89 |
| VSR deblur High | 0.724 | 0.624 | 28.51 | 38.19 | 29.31 |
| VSR deblur Ultra | 0.746 | 0.620 | 28.52 | 38.70 | 29.33 |
| unsharp mask 5:5:0.8 | 0.524 | 0.665 | 28.86 | 39.90 | 29.71 |
| unsharp mask 7:7:1.5 | 0.743 | 0.651 | 28.69 | 35.60 | 29.40 |

**Finding:** VSR's deblur is a sharpener. It doubles the detail's strength, but match
and PSNR both go *down*. That means the detail it adds isn't the detail that was
smeared, and it damages still areas (45.97 → 38.70 dB). A strong unsharp mask does
about as well. No setting brings back motion-blurred detail.

## Motion blur: our own network (shipped)

**Network** (`train_deblur.py`): it sees three blurred frames in a row, the one to fix and
its neighbours, because what's smeared in one frame is often clearer in another. It
works at half size, with each 2×2 of samples as four channels, so a few dilated 3×3
layers (1, 2, 4, 8, 4, 2, 1) see about 48 samples around, far enough for long smears.
The output is a correction added to the middle frame. The one in the player is
*causal* (`--causal`): it sees the frame and the two before it instead, so the player
needn't wait for the next frame. It's trained on:

- L1, weighted up where it moves;
- L1 on the fine detail alone, so the detail it puts back is the right detail;
- frame-to-frame change matched to the clean frames'.

**Results** (same test runs, 40k steps, about 7 minutes each to train):

| | Sharp (fine) | Match | PSNR moving | PSNR still | PSNR all |
|---|---|---|---|---|---|
| blurred input | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |
| VSR deblur Ultra | 0.746 | 0.620 | 28.52 | 38.70 | 29.33 |
| ours, width 32 (69k weights) | 0.393 | 0.691 | 29.27 | 45.76 | 30.16 |
| ours, width 48 | 0.405 | 0.698 | 29.35 | 45.84 | 30.24 |

Round 2 changed one thing at a time, at width 48:

| | Sharp (fine) | Match | PSNR moving | PSNR still | PSNR all |
|---|---|---|---|---|---|
| detail loss ×3 | 0.408 | 0.699 | 29.31 | 45.83 | 30.20 |
| reach doubled (dilations to 16) | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |
| both | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |

A stronger detail loss changed nothing. With the reach doubled (nine layers, out to 16)
the network learned nothing at all: its output is the input. That's the vanishing
problem below again, at that depth, and a residual (skip) connection between layers
would be the fix to try.

Seeing only the frames before costs almost nothing:

| | Sharp (fine) | Match | PSNR moving | PSNR still | PSNR all |
|---|---|---|---|---|---|
| width 32, a frame either side | 0.393 | 0.691 | 29.27 | 45.76 | 30.16 |
| width 32, the two before (**shipped**) | 0.392 | 0.687 | 29.19 | 45.66 | 30.08 |
| width 48, the two before | 0.400 | 0.696 | 29.29 | 45.75 | 30.18 |

Width 48 gains 0.1 dB for twice the work, so the player has width 32 (about 69,000
weights).

**In the player** (`crates/ss-cuda/kernels/deblur.cu`): before VSR and the skin texture,
in "Before upscaling", on the luma only. All nine of its 3×3 layers
run on the tensor cores, as the skin texture's do, at half size. Each thread reads its
weight fragments in the order `--header` lays them out. The last two frames' luma is kept
on the GPU. After a seek, a dropped frame or a step back, the frame stands in for the
ones it hasn't got, as in training. Against PyTorch, 0.09% of pixels differ by one code
value and none by more. It takes 1.2 ms a 1920×800 frame on an RTX 5070 Ti, about
1.6 ms at 1080p. The test runs exported through the whole player:

| | Sharp (fine) | Match | PSNR moving | PSNR still | PSNR all |
|---|---|---|---|---|---|
| blurred input | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |
| Sharpsight, off | 0.356 | 0.666 | 28.82 | 45.24 | 29.71 |
| Sharpsight, VSR Auto | 0.403 | 0.659 | 28.79 | 40.89 | 29.66 |
| Sharpsight, VSR deblur Ultra | 0.746 | 0.620 | 28.52 | 38.70 | 29.33 |
| Sharpsight, motion deblur (no VSR) | 0.392 | 0.684 | 29.18 | 45.06 | 30.07 |
| Sharpsight, motion deblur, then VSR Auto | 0.440 | 0.681 | 29.16 | 40.87 | 30.02 |

**Finding:** unlike VSR, it really recovers detail. Match and PSNR where it moves both
go up, and still areas are left alone. But it's cautious, getting back only a small part
of the missing sharpness. An L1-trained network settles on the average of what could
have been there.

**Training gotchas:**

- PyTorch's default initialisation made the activations vanish nine ReLU layers deep, so
  the network output nothing. He (Kaiming) initialisation fixed it.
- Large early steps killed the ReLUs. A learning rate of 3e-4 with the gradients clipped
  at 0.5 fixed it.

**v2, tried (9 December 2026), neither shipped** (blur test runs, PyTorch):

| | Sharp fine | Match | PSNR moving | Still | All |
|---|---|---|---|---|---|
| Blurred input | 0.350 | 0.671 | 28.84 | 45.97 | 29.73 |
| c32 (shipped) | 0.392 | 0.687 | 29.19 | 45.66 | 30.08 |
| Earlier frames lined up first (`--align`) | 0.381 | 0.686 | 29.16 | 44.78 | 30.05 |
| Leaky start (`--leaky 0.1`) | 0.392 | 0.687 | 29.22 | 45.67 | 30.11 |

Lining the frames up (with `flow.py`) made no difference where it moves and cost 0.9 dB
on still parts, as with the upscaler: the network finds the motion itself at this
reach, and the warp's own small errors show where nothing moves. The leaky start, which
rescued the denoiser, keeps more units alive here too but gains only 0.03 dB. Both are
under the roadmap's bar (+0.3 dB where it moves), so the shipped network stays.

**Next, for whoever picks this up:**

- Take a longer window of frames.
- Use a perceptual or adversarial loss, as the skin texture's discriminator does, to get
  past the cautious average. Watch match, so it doesn't just become a sharpener.
- Real phone footage to check against: the blur here is synthetic. It's physically
  modelled, but a real shutter's rolling, and real noise, are missing.
- Residual connections, to go deeper or reach further without the network dying.

## Upscaling: how good is VSR, and could we do better? (measured)

`scripts/upscale-bench/`. The held-out runs were shrunk to half size (960×400, with a
Lanczos filter), as a clean version (near lossless) and a streamed one (H.264 at
1.1 Mb/s). They were upscaled back to 1920×800 with each of VSR's families and levels
through Sharpsight's export, and with FFmpeg's bicubic and Lanczos scalers, then scored
against the originals over the whole picture. "Steady" is how much each frame's
fine-detail strength varies within a run, in per cent; 0 is steady, and detail that
comes and goes between frames scores high.

Scores over the 32 held-out runs. The Sharpsight rows were exported as 10-bit HEVC, so
they carry a light encode the FFmpeg rows don't: compare VSR with Sharpsight's own
Bicubic row.

**From the clean half-size version:**

| | Sharp fine | mid | coarse | Match | Flicker | Steady | PSNR |
|---|---|---|---|---|---|---|---|
| FFmpeg bicubic | 0.431 | 0.790 | 0.982 | 0.886 | 0.956 | 5.73 | 38.58 |
| FFmpeg Lanczos | 0.452 | 0.837 | 1.000 | 0.892 | 0.963 | 5.73 | 38.81 |
| Sharpsight, Bicubic (no VSR) | 0.435 | 0.755 | 0.959 | 0.879 | 0.928 | 5.79 | 38.10 |
| VSR Standard, High | 0.775 | 0.985 | 1.013 | 0.919 | 0.936 | 7.08 | 39.52 |
| VSR Standard, Ultra | 0.741 | 0.970 | 1.016 | 0.915 | 0.930 | 7.55 | 39.31 |
| VSR HighBitrate, High | 0.804 | 0.982 | 1.000 | **0.922** | 0.934 | 6.90 | **39.74** |
| VSR HighBitrate, Ultra | 0.778 | 0.981 | 1.000 | 0.922 | 0.938 | 6.74 | 39.73 |
| VSR Streaming (High = Ultra) | 0.877 | 1.381 | 1.529 | 0.837 | 0.949 | 7.65 | 31.02 |
| Auto, High, recover 1.0 | 0.767 | 0.984 | 1.027 | 0.918 | 0.952 | 6.82 | 39.55 |

**From the streamed half-size version (H.264, 1.1 Mb/s):**

| | Sharp fine | mid | coarse | Match | Flicker | Steady | PSNR |
|---|---|---|---|---|---|---|---|
| FFmpeg bicubic | 0.378 | 0.723 | 0.945 | 0.807 | 0.907 | 8.33 | 35.54 |
| FFmpeg Lanczos | 0.394 | 0.761 | 0.961 | 0.810 | 0.913 | 8.42 | 35.59 |
| Sharpsight, Bicubic (no VSR) | 0.392 | 0.696 | 0.924 | 0.806 | 0.876 | 7.59 | 35.42 |
| VSR Standard, High | 0.662 | 0.870 | 0.968 | **0.844** | 0.859 | 9.65 | **36.07** |
| VSR Standard, Ultra | 0.651 | 0.865 | 0.973 | 0.843 | 0.870 | 9.92 | 36.02 |
| VSR HighBitrate, High | 0.675 | 0.873 | 0.959 | 0.835 | 0.822 | 9.82 | 35.87 |
| VSR HighBitrate, Ultra | 0.657 | 0.871 | 0.958 | 0.833 | 0.831 | 10.06 | 35.84 |
| VSR Streaming (High = Ultra) | 0.823 | 1.300 | 1.473 | 0.788 | 0.944 | 9.09 | 30.73 |
| Auto, High, recover 1.0 | 0.641 | 0.877 | 0.988 | 0.836 | 0.879 | 8.99 | 35.89 |

**Findings:**

- **VSR is a real upscaler, not only a sharpener.** Its detail matches the original's
  better than Lanczos does (0.922 against 0.892 clean, 0.844 against 0.810 streamed),
  and PSNR is up by about 1 dB clean and 0.5 dB streamed. It still gets back only about
  80% of the fine detail's strength.
- **The right family matters.** HighBitrate is best on clean sources and Standard on the
  streamed one. **Streaming is the worst on both, even on the streamed source it's named
  for**: it makes the middle and coarse detail 1.3 to 1.5 times too strong, and costs
  5 to 9 dB. At 0.12 bits a pixel (as H.264), this streamed version sits right at the
  threshold where Sharpsight's Auto starts choosing Streaming. That threshold is
  probably too high, and the bitrate ladder below is the way to set it.
- **High beats Ultra** on almost every count, in every family.
- **Steadiness:** VSR's detail varies from frame to frame about a quarter more than plain
  scaling's (6.7 to 7.6 against 5.7 clean, 9.7 to 10.1 against 7.6 to 8.4 streamed).
  That's the detail that seems to come and go in motion. VSR works a frame at a time, and
  this is where an upscaler that sees the neighbouring frames could beat it.

**Next:**

- **A bitrate ladder** to calibrate Auto. Encode the runs at about eight bitrates (0.03
  to 1 bit a pixel) in H.264, HEVC and AV1, and find where each family starts winning
  on match and PSNR. That would replace Auto's guessed thresholds (0.12 and 0.3 bits a
  pixel, as H.264) and codec efficiency factors with measured ones.
- **Measuring damage from the picture itself**, not only from the bitrate. A re-encoded
  low-resolution source at a high bitrate is still damaged.
- **A temporal upscaler of our own**, 2× and trained on these frames, aimed at match and
  steadiness rather than at sharpness: done, below.

## Upscaling: our own network (shipped)

`scripts/upscale-train/`, and `crates/ss-cuda/kernels/upscale.cu` in the player, as the
"Sharpsight" upscaler (the default), and as a blend with VSR.

**Network** (`train_upscale.py`): it sees the luma of the frame and the two before it.
Seven dilated 3×3 layers (1, 2, 4, 8, 4, 2, 1) give the detail to add to a bicubic 2×
upscale; the colour is bicubic. Two sizes, both trained on Tears of Steel plus runs from
Sintel and Big Buck Bunny, from clean and streamed half-size versions alike:

- **Normal**: width 48, at half the low-res size (each 2×2 of samples as channels).
- **Ultra**: width 32, at the low-res size itself, for about 1.5 times the time.

It's trained on L1 (weighted up where it moves), L1 on the fine detail, and
frame-to-frame change matched to the original's, like the deblur. Nothing it learns from
is VSR's output: NVIDIA's licence rules that out, so VSR is only scored against.

**Results** (the same 32 held-out runs as above; the PyTorch rows are the network's own
output, the others exported through the player as 10-bit HEVC):

| From clean | Match | Steady | PSNR |
|---|---|---|---|
| VSR HighBitrate, High (VSR's best) | 0.922 | 6.90 | 39.74 |
| Normal, PyTorch | 0.918 | 6.47 | 39.92 |
| Ultra, PyTorch | 0.926 | 6.97 | 40.31 |
| Normal, in the player | 0.914 | 5.97 | 39.48 |
| Ultra, in the player | 0.921 | 6.18 | 39.77 |
| **VSR blended with Normal, 50%, in the player** | 0.924 | 6.03 | 39.94 |
| VSR blended with Ultra, 50%, in the player | 0.926 | 6.15 | 40.01 |

| From streamed | Match | Steady | PSNR |
|---|---|---|---|
| VSR Standard, High (VSR's best) | 0.844 | 9.65 | 36.07 |
| Normal, PyTorch | 0.833 | 9.41 | 35.96 |
| Ultra, PyTorch | 0.840 | 9.97 | 36.08 |
| Normal, in the player | 0.835 | 8.25 | 35.91 |
| Ultra, in the player | 0.841 | 8.60 | 36.01 |
| **VSR blended with Normal, 50%, in the player** | 0.846 | 8.51 | 36.15 |
| VSR blended with Ultra, 50%, in the player | 0.848 | 8.71 | 36.17 |

**Findings:**

- **Ultra is level with VSR's best**, on both sources, and steadier. Normal is a little
  behind. Ours is less sharp (fine-detail strength about 0.69 against VSR's 0.80), and
  sharpening it doesn't close the gap: what it lacks is detail, not strength.
- **The blend beats both.** Ours and VSR go wrong in different places, so their average
  is better than either: +0.2 dB on VSR clean and +0.1 streamed in the player, and
  steadier (6.90 to 6.03). The PyTorch mix promised more (+0.6 to +0.7 dB clean); part
  of the gap is the player's kernel and encode, which cost our network about 0.4 dB on
  its own too. 30% is sharper and 50% steadier, at the same PSNR. Blending Ultra instead
  of Normal gains only 0.07 dB for half a millisecond more, so the blend uses Normal.
- **The player's kernels match PyTorch** to 0.04 of an 8-bit step on average (0.19 at
  most for Normal, 0.31 for Ultra), with the colour exactly kept. At 960×400 in, Normal
  takes about 1.1 ms and Ultra about 1.6 ms on an RTX 5070 Ti.

**What didn't work:**

- **A clean-up before VSR** (`--scale 1`, the same network at the same size): +0.1 dB
  at most (39.86 against 39.74 clean, 36.10 against 36.07 streamed). VSR's own Denoise
  before upscaling is much worse: 37.98 clean, down 1.8 dB.
- **More training data** (adding the Sintel and Big Buck Bunny runs) did little: the same
  for a width-32 half-size network (39.64 against 39.61 clean), and for Ultra the same
  clean but 0.1 dB down streamed (36.08 against 36.18), a little steadier. Width matters
  more than data at this size.
- **A steadier on VSR's output** (`train_steady.py`): it sees VSR's frame and the two
  before, and was meant to keep detail from coming and going. Trained, it went dead (its
  output is its input). Hand-made versions show why: without lining the frames up,
  averaging them was worse than doing nothing even on synthetic flicker. Lined up with
  `flow.py`, a hand-made steadier on VSR's real output changed almost nothing
  (+0.04 to +0.06 dB, steadiness the same). VSR's variation between frames isn't random
  noise that averaging removes.
- **Lining up the upscaler's own frames** (round 3, `--align`): the same scores as
  without, to the second decimal, and slightly less steady (6.59 against 6.47 Normal,
  7.11 against 6.97 Ultra). The network already finds what it needs in the unaligned
  frames, at this reach. So the player has no flow kernel yet; that waits for a use that
  needs it (motion-compensated denoising, in [roadmap.md](roadmap.md)).

## Denoising: our own network (shipped)

`scripts/denoise-train/noise.py` makes the data, and the deblur's trainer and kernel
(`train_deblur.py --set noise`, `deblur.cu` built with `-DDENOISE`) do the rest: the
same network shape (causal, width 32, this frame and the two before), trained for noise.

**Data**: each of the Tears of Steel runs gets one kind of noise, then is encoded as HEVC
at 0.15 to 0.6 bits a pixel. A tenth are left clean, most get sensor noise (in linear
light, each colour's own, rising with the light over a floor, slightly blurred as
demosaicing does), and the rest film grain (mostly the same on all three colours,
strongest in the middle tones).

**Training died twice, then didn't.** The first network ended up adding nothing; the
check on the last layer's weights (under a millionth) didn't catch it, as they were
small but not zero. What happened: the last hidden layer's units switched off within the
first hundred steps (49% alive to 2%), in the deblur's training as well, which recovers
through the few left and this one didn't. Even a single linear filter couldn't beat
doing nothing on the full mix, though a plain blur gets 40% closer on the sensor-noise
runs: blurring makes the grain and clean runs worse, so at first, averaged over a batch,
there's no direction to go. Trained on sensor noise and clean runs only (`--kinds
sensor,none`), with a leaky ReLU at first (`--leaky 0.1`, easing to a plain ReLU by
halfway so the kernel's unchanged), it starts adding at about step 3000 and learns. The
dead check now looks at how much the network changes the picture, a quarter of the way
in and at the end.

**Results** (the 32 held-out runs, all kinds; PSNR by kind as well):

| | PSNR, all | Sensor noise | Grain | Clean | Match |
|---|---|---|---|---|---|
| Noisy input | 37.06 | 35.36 | 37.88 | 47.54 | 0.915 |
| Ours, PyTorch | 40.08 | 40.16 | 39.19 | 46.83 | 0.943 |
| FFmpeg nlmeans (s=2.5) | 38.76 | 37.25 | 39.52 | 44.88 | 0.938 |
| FFmpeg fftdnoiz (sigma 5) | 38.53 | 37.39 | 38.87 | 43.69 | 0.928 |
| FFmpeg atadenoise | 37.08 | 35.43 | 37.86 | 45.95 | 0.913 |
| Ours, in the player | 39.63 | 39.65 | 38.83 | 45.41 | 0.929 |
| Ours at 0.5, in the player | 38.96 | 38.41 | 38.57 | 45.69 | 0.921 |
| VSR Denoise, High, in the player | 38.43 | 37.45 | 38.49 | 44.87 | 0.916 |

(The player's rows are exported as 10-bit HEVC, which costs a little on its own; the
input row isn't.)

**Findings:**

- **+4.3 dB on sensor noise in the player**, twice VSR's Denoise (+2.1), and 1.3 dB over
  the best FFmpeg denoiser overall in PyTorch, so it passes the roadmap's bar (1 dB). Match
  rises too (0.915 to 0.929): it's taking noise off, not detail.
- **It isn't for film grain or clean video.** It takes some grain off (it was never shown
  grain, and grain looks like noise), and costs clean video about 0.7 dB (in PyTorch).
  The slider says so; a grain mode would need grain in training, with the grain kept as
  part of the target.
- **The kernel matches PyTorch** (2% of samples a code apart, none more) and takes about
  1.8 ms a frame at 1920×800 on an RTX 5070 Ti.
- **Not tried yet: lining the frames up first.** The lined-up version takes about ten
  times as long to train, and lining up made no difference to the upscaler; it's the next
  thing to try here, along with a version that judges the noise level and backs off on
  clean video.

## Upscaling: our network at 4K and in HDR (measured)

**At 4K.** With 1080p in (4K out), Normal takes 6.1 ms a frame and Ultra 9.7 ms on an
RTX 5070 Ti (720p in: 2.8 and 4.4), timed while a training run shared the GPU. That fits
a 60 fps frame (16.7 ms), though Ultra with VSR as well at 4K leaves little room. The
kernel spends more on reading its inputs and weights than on the tensor-core work (six
loads to every four products), so the next speed-up would be a rework of how it loads
them (tiles in shared memory, larger products), not a smaller network.

**In HDR.** The network was trained on SDR video only. HDR goes to it as VSR's does: as
PQ in 10 bits, for an HDR display (an SDR display gets it tone mapped first, which is
what it was trained on). Two checks (`scripts/upscale-train/hdr_check.py` in PyTorch,
and exports through the player), with HDR made from the test runs: their light (BT.1886,
white at 203 nits, as HDR video puts SDR white) in BT.2020, coded as PQ.

| PyTorch, gain over bicubic (dB) | SDR | PQ |
|---|---|---|
| Normal, clean | +1.42 | +0.95 |
| Ultra, clean | +1.82 | +1.15 |
| Normal, streamed | +0.35 | +0.16 |
| Ultra, streamed | +0.44 | +0.20 |

| Through the player, HDR10 out (4 runs, near-lossless in) | PSNR (PQ luma) |
|---|---|
| Bicubic | 44.46 |
| VSR Standard, High | 45.35 |
| Normal | 45.45 |
| Ultra | 45.88 |

It still beats bicubic, and VSR, in PQ, by less than in SDR. Stretching PQ so SDR white
lands where it does in SDR, before the network and back after, changed almost nothing
(+0.97 against +0.95 Normal), so the player gives it PQ as it is. A network trained on
HDR video would likely do better; there's no HDR training data yet.

## Choosing VSR's family: a bitrate ladder (measured)

Auto's guess of the source type (Standard, HighBitrate or Streaming, from the video's
bits per pixel and codec) was set by hand. To set it from data: 11 of the test runs
encoded at half size with NVENC in H.264, HEVC and AV1, at six bitrates each (0.04 to 0.8
bits a pixel as they came out), each upscaled by VSR's three families at High through the
player, and scored against the originals. PSNR:

| H.264, bits a pixel | 0.041 | 0.078 | 0.152 | 0.326 | 0.565 | 0.804 |
|---|---|---|---|---|---|---|
| Lanczos | 29.99 | 32.31 | 34.39 | 36.36 | 37.44 | 37.86 |
| Standard | **30.15** | **32.57** | **34.79** | **36.98** | 38.23 | 38.64 |
| HighBitrate | 29.98 | 32.34 | 34.55 | 36.85 | **38.26** | **38.74** |
| Streaming | 28.40 | 29.64 | 30.45 | 30.95 | 31.07 | 31.09 |

HEVC and AV1 run the same way. HighBitrate starts to beat Standard at about 0.53 bits a
pixel in H.264, 0.39 in HEVC and 0.28 in AV1: AV1 needs about 1.9 times fewer bits than
H.264 for the same result, as assumed, and HEVC about 1.4 (1.6 was assumed).

**Findings:**

- **Streaming never wins.** It sharpens hard (fine detail at 1.0 to 1.3 times the
  original's strength, where the others are at 0.65 to 0.97) and scores 1.7 to 7.6 dB
  below Standard, even at 0.04 bits a pixel, and the gap was still wide at the lowest bitrate
  tried. Auto no longer picks it; it's still there to choose, for those who like the look.
- **The Standard to HighBitrate line** is now 0.5 bits a pixel as H.264 (it was 0.3), with
  HEVC counted at 1.4 times H.264. The two are close around the line (under 0.15 dB), and
  HighBitrate is steadier at every bitrate.
- These are clean encodes of one film; real streams' damage (several encodes, scaling,
  noise) may differ, so the numbers are a starting point.

## Stabilisation (shipped)

`sharpsight/src/steady.rs`. Each frame, the GPU makes a small copy (480 wide) of the
picture; the CPU finds the camera's motion from the last one, by matching 12×7 blocks
(at half that size within 6 samples, then at 480 wide within 2, with a sub-sample step),
and taking the average of the blocks that agree with their median. Too few agreeing
blocks (things moving on their own, or a flat picture) means no motion is known; a
poor match everywhere is a cut. The pan is the motion's average over about a second; the
shake (the rest) moves a crop window to follow it, drifting back to the middle over about
two seconds, within a margin of 2% to 8% each side (the slider). Shifts only, not turns.
It costs under 1.5 ms of CPU a frame. The crop is applied as the picture's drawn, so
exports and screenshots aren't steadied.

**Test**: Tears of Steel frames shaken by a known handheld-like motion (smooth random
shifts of about 14 and 10 samples, plus a slow pan), made small as the player does.
Shake is the frame-to-frame change in where the picture's seen, less its half-second
average:

| | Shake (samples a frame, 1920 wide) |
|---|---|
| As shaken | 5.04 |
| Steadied, first version (pan over 0.4 s, back over 1 s, median) | 1.93 |
| Steadied, as shipped (pan over 1 s, back over 2 s, average of agreeing) | 1.31 |

About three quarters of the shake goes. In a simulation fed the true sideways motion,
the same smoothing leaves about 12% of the shake, so roughly half of what's left comes
from measuring at a quarter of the picture's size.

## Speed: half-float sums in the networks (shipped)

The denoiser, the deblur and the upscaler share their layer code (`nnconv.cuh`): 3×3
convolutions on the tensor cores. GeForce cards sum half-float products into half floats
at twice the rate they sum them into floats, from RTX 20 on (RTX 30, 40 and 50 the same);
workstation and data-centre cards run both at full rate, so there it's no faster, and no
worse. Timed with the checkers (`crates/ss-cuda/examples`) on an RTX 5070 Ti:

| ms a frame | Float sums | Half sums | Half, 16 channels a product |
|---|---|---|---|
| Denoise, 3840×1600 | 4.75 | 2.76 | 2.69 |
| Upscaler Normal, 1920×800 ×2 | 3.16 | 2.04 | 1.78 |
| Upscaler Ultra, 1920×800 ×2 | 5.39 | 3.46 | 3.15 |

What it costs: the denoised luma differs from the float-sum kernel's by one 8-bit step
on 1.5% of pixels (none by more), the upscaled colour by one 10-bit step at most, so
no score moves. Half sums are on for all of them, with no setting: there's nothing to
see either way. The larger product (m16n8k16) needs compute 8.0 and the PTX is for 7.5
(RTX 20 on), so it was left off at first. It's now built as a second set of PTX
(`*_k16.ptx`, compute 8.0), chosen on RTX 30 and newer (`SHARPSIGHT_NO_K16=1` for the
old). In the player (1080p to 1440p or 4K, the upscaler at Ultra) it took the upscale
stage from 5.0 to 4.4 ms; denoise and deblur barely moved. Its output against the old
kernels', through an export (Tears of Steel at 4K, denoise, deblur and skin texture on,
HEVC at CQ 8): 44.6 dB, a mean of 1 code, scattered over the texture with no blocks or
seams, drifting down a little over 48 frames as the networks feed on their own past
frames. Two k16 runs were identical.

In the player, a 4K video at 60 fps with denoise, deblur, skin and steady on took 22 ms
a frame with VSR Ultra (26 before), so it still can't keep up: VSR's own pass at the
video's size is 12 ms of it. With Sharpsight as the source type it's 10 ms. 1080p at
60 fps to a 4K screen, all on, with the blend: 8.7 ms (11 before). Skin texture keeps
float sums: most of its time is its first and last layers, which aren't on the tensor
cores.

Against VSR, the upscale stage alone in the player (a 4K screen, the GPU otherwise idle):

| ms a frame | 1920×800 in | 1280×534 in |
|---|---|---|
| VSR Low | 1.2 | 2.0 |
| VSR High | 3.6 | 1.9 |
| VSR Ultra | 3.5 | 1.9 |
| Sharpsight Normal | 2.4 | 1.4 |
| Sharpsight Ultra | 4.6 | 2.4 |

About the same: ours makes twice the size where VSR makes the screen's, and VSR's times
swing more from run to run. Anything else on the GPU (a game, another player) doubles
these readings, so they're taken with nothing else running.

## Upscaling: colour edges from the network's luma (shipped)

Our upscaler's network works on luma. Colour was each channel upscaled bicubically, with
the network's luma change added to all three equally, so the colour stayed as bicubic
made it and coloured edges stayed soft. Now the change goes on each colour times that
colour's slope against luma, fitted over the 4x4 samples the bicubic reads (weighted by
nearness, as the converter's chroma from luma), and trusted as far as luma explains the
colour there. Weighted least squares is linear, so the slopes' luma always comes to 1 and
luma is exactly as the network made it. It needs no training, and adds little to
`upscale_out`.

`scripts/upscale-train/chroma_check.py`, on the CPU: Tears of Steel's test frames shrunk
in full colour (as if the colour came at the video's own size, the case with least to
gain), and a made frame of coloured text, through Ultra (u32s1a); PSNR:

| | RGB | luma | chroma | colour edges |
|---|---|---|---|---|
| Tears of Steel (8 runs), before | 44.37 | 45.57 | 54.79 | 46.51 |
| after | 44.43 | 45.57 | 55.07 | 46.97 |
| coloured text, before | 32.34 | 38.57 | 35.83 | 23.39 |
| after | 34.28 | 38.53 | 37.92 | 25.80 |

Seven of the eight runs gained (one lost 0.02 dB at the edges). Squaring the trust, or
clamping the slopes to 0..3, made no difference worth having.

## Video shown at its own size: supersampling and compression clean-up (measured)

Shown 4K on a 4K screen, there's no room for our 2x upscaler, and only VSR's same-size
clean-up runs. Two ways to put our own networks there were tried, on a new set
(`scripts/cleanup-train/compress.py`): Tears of Steel's 145 runs (1920x800, 24 fps)
encoded on the GPU in H.264, HEVC or AV1 at 0.03 to 0.2 bits a pixel (1.2 to 7.4 Mb/s),
a tenth nearly clean at 0.8. Scored on the 32 held-out runs, luma:

| Method | PSNR | finest detail | H.264 | HEVC | AV1 | nearly clean |
|---|---|---|---|---|---|---|
| the video itself | 39.54 | 0.834 | 36.04 | 42.72 | 42.80 | 49.58 |
| clean-up network (c32i) | 39.64 | 0.819 | 36.14 | 42.90 | 42.86 | 49.39 |
| ours 2x (Ultra), shrunk back | 39.54 | 0.849 | 36.08 | 42.78 | 42.74 | 48.45 |
| ours 2x (Normal), shrunk back | 39.51 | 0.829 | 36.06 | 42.73 | 42.69 | 48.32 |
| FFmpeg deblock | 39.36 | 0.837 | 35.97 | 42.36 | 42.47 | 47.45 |
| FFmpeg nlmeans s=2 | 39.39 | 0.818 | 36.02 | 42.47 | 42.48 | 46.98 |

- **Clean-up network** (the deblur's, causal, width 32, `train_deblur.py --set
  compress`): from scratch it went dead twice (it learns that leaving the picture alone is
  nearly the best it can do); started from the denoiser (`--init n32s --lr 1e-4`) it gains
  0.1 dB, loses some of the finest detail, and harms clean video a little. Today's
  encoders' errors at these rates are small (2 to 5 codes) and structured, and a small
  three-frame network finds little it can take back. Not shipped. (The denoiser's gain on
  noise was 4 dB.)
- **Supersampling** with our upscaler (`supersample.py`: 2x, then each 2x2 averaged):
  no closer to the original, with a little finer detail at Ultra. It's in the player as
  an option, off by default ("Supersample" under Sharpsight's upscaler), for those who
  like the look; at 4K it costs four times what 1080p does. Measured: a made 4K60 clip
  on a 4K screen took 24 ms a frame (the upscaler 18 of it), so 40 fps and dropping; 4K
  at 24 or 30 fps keeps up.
- FFmpeg's (LGPL) deblock and nlmeans both make it worse.

**Blocks that sharpening brings out (2026-12-11).** A phone clip (1080x1920, H.264) in a
window a little smaller than itself looked blocky, and clean full screen and in other
players. Turning things off one at a time: enhancement off, clean; motion deblur and skin
texture off, still blocky; Sharpen at 0, clean; Supersample on, clean. Nothing upscales a
video shown no bigger than itself, so the display's sharpening (0.75) lands on the clip's
own 8x8 blocks at about their own size, and their faint steps in smooth skin stand out.
Full screen, our upscaler runs first and its picture has no steps to find. Shrinking
first wasn't it: a 1019x1811 window, where nothing's shrunk, was as blocky. So the PSNR
above undersells supersampling where sharpening follows.

What supersampling costs there, RTX 5070 Ti, engine-test, a made 1080x1920 clip (Big
Buck Bunny turned upright, H.264 at 8 Mb/s) at 1019x1811, motion deblur 1.0 and skin
texture 0.42 on, GPU ms a frame:

| | Supersample off | on, Ultra | on, Normal |
|---|---|---|---|
| 60 fps | 2.3 | 7.3 (5.9 without deblur and skin) | 4.3 (without) |
| 30 fps, NVIDIA's frame generation to 60 | 8.6 | 15.7, peaks 17.9 | |

The upscaler is 4.3 ms (Ultra) or 2.6 (Normal), reading back 2160x3840 1.2 more, and frame
generation at 2160x3840 7.8 against 5.9 at the clip's size. 60 fps fits easily. 30 fps
with frame generation took 15.7 ms of the 33 ms a source frame has, and dropped nothing
headless; the drops seen in the player weren't reproduced.

The cause was a regression in v1.0.10: making Sharpsight's upscaler the default also
stopped VSR's clean-up at the video's own size (the engine took ours as the family, whose
VSR mode is bicubic, so nothing ran when ours didn't upscale). Up to 1.0.9, VSR Standard
High deblocked such video before the display sharpened it. Measured on a blockier made
clip (the upright Bunny at 2.5 Mb/s) at 1019x1811, the block grid's strength after
sharpening (steps across 8-pixel block edges over steps elsewhere; 1.0 is no grid):

| | Block grid | GPU ms (upscale) |
|---|---|---|
| Nothing (1.0.10) | 1.12-1.14 | 2.3 |
| Supersample, Ultra | 1.07-1.08 | 5.9 |
| VSR Standard High at the clip's size | 0.99-1.00 | 3.8 (3.1) |

So VSR's own-size clean-up is back with Sharpsight's upscaler, with the source type and
level set for VSR (`Upscale::own_size`); ours still runs whenever the picture's shown
bigger, or supersampled. Macs have no VSR, so there it's still scaled plainly.

That wasn't all of it: the player's window (751x1335 pixels at 125% scaling) was below
the clip's size, so the picture was first shrunk to 3/4 (810x1440, shrinking first is
also new in 1.0.10) and VSR cleaned that up. Shrunk, the 8-pixel blocks fall between
pixels and VSR clears less of them. Block grid before sharpening, the same clip at
751x1335: shrunk then VSR 1.045, VSR then shrunk by the display 1.015 (VSR at full size
1.01). So video up to 1080p, either way up, isn't shrunk by the 3/4 step when VSR cleans
it up (the half and smaller steps stay): VSR on the whole 1080x1920 picture took the
frame from 3.6 to 5.2 GPU ms, nothing dropped. Clearly better in the player, though still
not as clean as full screen.

Full screen, that clip's shown bigger than itself, so our upscaler makes it twice the size
and the display shrinks that: supersampling. So Supersample is now Auto, On or Off, and
Auto (the default, Windows for now) supersamples video up to 1080p either way up, giving
it up at a size if the frame's GPU time averages over 80% of the frame's (after a second
of warming up). At 751x1335: 7.2 GPU ms at 60 fps, 15.4 of 33 at 30 fps with frame
generation, nothing dropped past the start. In the player it looked as clean as full
screen.

The display's sharpening when it shrinks the picture: the centre pixel was the widened
Catmull-Rom shrink, but its four neighbours were bilinear taps of the unshrunk picture a
screen pixel away, so sharpening mixed the full-size picture's finer detail (and blocks)
back in. Now the display shrinks into a picture the size shown first (render.rs, the
shader's `fs_shrink`), then sharpens that 1:1, only when it's both shrinking and
sharpening. The difference is small (in a simulation and in screenshots: a little crisper
at edges, mean 0.3 of 255 over the picture), and it costs nothing measurable: drawing a
2160x3840 picture sharpened, RTX 5070 Ti, a frame's draw and wait (`render::tests::
shrink_pass_cost`): full screen at 1215x2160, 0.93 ms against 0.95 before; at 751x1335,
0.78 against 0.81 (the one-pass version's neighbour taps across the big picture cost
about what the extra pass does).

That clip also decoded on the CPU: FFmpeg asked NVDEC for 36 surfaces (its references
and reordering, 2, the 8 extra frames and one per frame thread), over NVDEC's 32, so
cuvidCreateDecoder failed. The decoder now tries the GPU once more with one thread (no
frame threads) and, if still needed, fewer extra frames (shim.c `reopen_if_stuck`): made
clips that asked for 34 and 35 now decode on the GPU. Headless, CPU decoding wasn't
what dropped frames (9.1 against 8.0 ms with supersampling at 60 fps), but it costs the
CPU and an upload a frame.

## Video shown well below its size: shrinking first, in linear light (shipped)

A 4K video in a window, or on a 1080p screen, was enhanced at 4K and then shrunk by the
display: the networks and VSR did up to sixteen times the work that's seen, and the
display's shrink, averaging as the picture's stored (gamma), dimmed fine bright detail.
Now `kernels/shrink.cu` shrinks the decoded planes first, in their own format, to the
first step of a ladder (1/4, 3/8, 1/2, 3/4 each way) at least as big as what's shown, so
a window being dragged doesn't change the size (and restart the networks' history) at
every pixel. Supersample turns it off (it wants the full picture).

How to shrink was scored on the CPU (`scripts/downscale-check`), against the
linear-light area average (what a camera with that many pixels would see), on test
patterns and on Tears of Steel's frames, with the same widened Catmull-Rom:

| Shrunk 3x | thin lines | stars | white text | red/green stripes | Tears of Steel |
|---|---|---|---|---|---|
| as stored (before) | 18.59 dB, 24% bright | 31.14, 13% | 26.46, 73% | 13.34, 38% | 37.42 |
| linear RGB | 19.54, 106% | 31.97, 114% | 33.22, 103% | 20.92, 100% | 37.19 |
| linear luma | 19.54, 106% | 31.97, 114% | 33.22, 103% | 15.74, 55% | 37.24 |
| linear luma, clamped | 34.45, 86% | 45.46, 75% | 36.75, 102% | 15.74, 55% | 38.86 |
| linear RGB, clamped | 34.45, 86% | 45.46, 75% | 36.75, 102% | 20.92, 100% | **38.95** |

(Brightness as a share of the reference's. At 2x, Tears of Steel: 52.48 as stored,
55.08 linear RGB clamped, 54.92 linear luma clamped.) In linear light alone, the
kernel's negative lobes ring into dark halos around bright detail, which costs as much
as the light gains; clamping each output to the range of the samples it covers removes
that, and is what makes linear light pay. The CUDA shrink works on YUV, so it does luma
in linear light (gamma 2.4, or PQ) and chroma as stored, all clamped; the display's
shader works on RGB and does each colour in linear light, clamped.

On the GPU (RTX 5070 Ti, engine-test, a made 4K60 clip in a 1280x720 window with denoise,
deblur and skin texture on): 3.2 ms a frame, against 10.7 with the networks at 4K
(`SHARPSIGHT_NO_SHRINK=1`); the shrink itself is 1.2 ms. The display's shrink, on a made 4K
zone plate in a 960x540 window, enhancement off: the old shader (as stored) shows false
rings either side of the centre; the new one turns detail too fine for the window into
even grey, as it should, and the CUDA shrink's picture matches it.

## Frame interpolation from the flow hardware (in the player, as a choice)

Our own in-betweens (roadmap B6) take their motion from the GPU's optical flow hardware
(`crates/ss-cuda/src/oflow.rs`: our own declarations of the driver's library, from NVIDIA's
BSD-3 2.0 headers), both ways. Then, without a network (`kernels/interp.cu`, and
`scripts/interp-train/interp.py` the same in NumPy): Super SloMo's approximation of the
flow from the new frame back to each, both frames sampled there, weighted by nearness in
time and by how far the flow agrees with the flow back, blended.

**The hardware's flow.** On a made picture moved by a known amount (`sharpsight
flow-test`, 1080p, grid 1, slow) it's off by 0.02 to 0.19 pixels. One direction costs,
on an RTX 5070 Ti:

| | grid 4, fast | grid 4, slow | grid 2, slow | grid 1, slow |
|---|---|---|---|---|
| 1080p | 0.74 ms | 1.76 ms | 4.48 ms | 9.38 ms |
| 4K | 2.08 ms | 6.08 ms | 15.8 ms | 34 ms |

So the player finds motion on at most 1080p (4K frames are shrunk first), once a pair,
both ways: about 1.5, 3.5 and 9 ms a pair for Low, Medium and High. The kernel agrees
with `interp.py` to a mean of 0.03 to 0.08 codes (0.2 to 1.1% of pixels more than 2 codes
off, where the two sample flow differently) and takes 0.10 ms a frame at 1920x800.

**Scores.** Tears of Steel's held-out runs (`score.py`): 544 groups, the middle of three
frames (t = 1/2) and the inner two of four (1/3, 2/3), against the real frames; luma
PSNR over the frame, and over the edges of moving things (21% of these frames). Pooled:
the PSNR of the error over every target at once, the one to go by (an average of each
target's PSNR is ruled by easy frames, and an exact one counts as 100 dB):

| Method | t = 1/3 | t = 1/2 | t = 2/3 | all | edges of moving things |
|---|---|---|---|---|---|
| repeat the nearer frame | 18.58 | 18.75 | 18.80 | 18.71 | 17.00 |
| blend the two | 19.79 | 20.61 | 19.90 | 20.15 | 18.48 |
| move along the flow, blend (OpenCV's DIS flow, CPU) | 20.50 | 22.24 | 20.78 | **21.23** | **19.38** |
| the same on the hardware's flow (grid 2) | 20.41 | 21.78 | 20.67 | 21.01 | 19.10 |
| hardware flow + a small network (i32) | 19.94 | 21.21 | 20.21 | 20.51 | 18.71 |

Gaps here are two and three film frames (83 and 125 ms), twice to three times what 24
fps on a 60 Hz screen asks, and pooling is ruled by the fastest motion, so the numbers
read low; the order is what counts. The hardware's flow comes within 0.2 dB of DIS at
a hundredth of the cost. (Averaging each target's PSNR made the hardware look 9 dB
worse at 1/3 and 2/3: on black title frames DIS finds no motion, exactly, while the
hardware returns some, and an exact frame scores 100.)

**The network didn't earn its place.** `train_interp.py`: 69k weights at half size,
taking both frames moved along the flow, their difference, the flows and their
disagreement, and t; it corrects the flow and the mask between the two frames, and
starts out as exactly the baseline. 30k steps on patches centred on moving edges, L1
plus a detail term. Held out, it scores 0.5 dB *below* the baseline (and would cost
several milliseconds a frame where the blend costs 0.1). Most likely the patches, picked
for moving edges, taught it things that don't hold over whole frames. So the player
uses the baseline; the scripts stay for a later try (a wider net, whole frames, or
DIS-quality flow as the teacher).

**In the player.** Frame generation's "Made by: Sharpsight" uses it instead of NVIDIA's
SDK: RTX 20 and newer, nothing to install, and it takes 16-bit (HDR) frames. In
engine-test (4K out, our upscaler on, GPU otherwise idle), 24 fps to 60 Hz: the frame
generation stage 7.9 ms a frame against NVIDIA's 8.8, no drops; 60 fps to 120 Hz: 3.9
against 3.6 ms, 1 dropped against NVIDIA's 50. Both make the same frames at the same
times; how they compare by eye is still to be looked at.

## SDR to HDR by a formula (in the player, as a choice)

RTX HDR needs NVIDIA's SDK. Sharpsight's own (`kernels/hdr.cu`, with the same sliders) is
a formula: linear light (BT.1886's 2.4); luma left as it is up to a knee at 0.4 (68% of
the signal), so faces and the middle tones are as bright as SDR is on that display (its
SDR white, scaled by "Middle grey"); above, `knee + (1 - knee)(u + (r - 1) u^p)`, which
leaves the knee with the slope it had and reaches the peak at SDR white ("Contrast" sets
p, 1.5 to 4.5, 3 by default); each channel scaled with luma (hue kept), "Saturation" about
it; BT.2020, PQ, 10 bits, as RTX HDR gives. There's no HDR original to score against, so
`scripts/hdr-check/sdr_to_hdr.py` measures what it does, on 46 Tears of Steel frames (SDR
white 203 nits, peak 650):

| Setting | mean nits | median | 99th percentile | brightest | frame over 300 nits |
|---|---|---|---|---|---|
| SDR as SDR | 25.8 | | | 203 | 0 |
| default | 29.2 | 10.7 | 321.8 | 631 | 1.11% |
| contrast 50 | 30.5 | 10.7 | 368.8 | 635 | 1.37% |
| contrast 150 | 28.4 | 10.7 | 285.8 | 627 | 0.90% |
| peak 1000 | 31.9 | 10.7 | 443.2 | 967 | 1.52% |
| middle grey 70 | 38.9 | 15.0 | 360.4 | 633 | 1.35% |

The middle tones stay put and about 1% of the frame goes bright, which is the intent. A
stretched gradient's steps grow: between neighbouring 8-bit codes near white they're 3.8
PQ codes on average (7 at most) where SDR shown as SDR has 1; hence "Debanding", on by
default: a code of triangular noise before the stretch and half a 10-bit code after,
changing every frame.

On the GPU, the kernel gives exactly the formula's codes (an ignored test, `cargo test -p
sharpsight-cuda -- --ignored`: every grey and 216 colours, two settings, 0 codes off), and
costs next to nothing (the whole convert stage was 0.2 ms at 1920x800). Beside RTX HDR on
the same Tears of Steel shot (engine-test `--hdr ours|rtx`, a 1000-nit screen, SDR white
203, defaults):

| | mean nits | median | 99th percentile | brightest | frame over 300 nits |
|---|---|---|---|---|---|
| SDR as SDR | 44.3 | 31.8 | 177 | 203 | 0 |
| Sharpsight's | 52.8 | 31.7 | 396 | 656 | 2.4% |
| RTX HDR | 68.4 | 42.0 | 422 | 656 | 3.3% |

Both are BT.2020 PQ. Ours keeps the middle tones and their colour exactly as SDR shows
them (on the shot's equipment, R/G 1.328 and B/G 2.006 against SDR's 1.328 and 2.003);
RTX HDR brightens them by about a fifth and saturates them by about 7%, and lifts more of
the frame. Its look is punchier, ours truer to the SDR grade. RTX HDR stays the default
(it's what NVIDIA's users know); ours is the choice without the SDK.

## Speed: the networks on Apple's Metal (measured)

The Mac build (`crates/ss-metal`, macOS only) runs the same trained networks as the CUDA
build, from the same weight headers. Those headers hold each layer's weights as NVIDIA's
tensor cores take them (`mma.m16n8k8`'s B operand: lane `g * 4 + t` holds input channels
`t * 2` and `+ 1` of output channel `g`). Metal's 8x8 SIMD group matrices load plain rows
instead, so the weights are put back in `[tap][in][out]` order when they're loaded
(`weights.rs`). The check that the order was read right: where a header says a layer is
padded ("3 -> 32 (as 16 -> 32)"), exactly those channels come out zero. The Metal layers
(`shaders/nnconv.metal`) match a plain float CPU version of the network to within 0.003
for both upscalers with direct layers, and 0.0053 with the Winograd middle layers (below)
(`the_network_matches_the_cpu`).

How the direct layer works. Each pixel's channels sit together as half floats. Channel
buffers have a 16-pixel border of zeros all round (twice the most any layer is dilated by,
for Winograd's tiles), so taps
outside the picture need no checks. Layers write only inside it: a SIMD group's last
block at the right edge goes through threadgroup memory, so only the picture's pixels are
written. A SIMD group works 16 pixels of a row (two 8-pixel matrix rows), all the output
channels, with float sums started from the bias. A threadgroup is 4 SIMD groups, one a
row. The shaders compile from source when first wanted (the Command Line Tools have no
`metal` compiler), in about 60 ms.

Timed on an M4 Pro (16 GPU cores, nothing else on the GPU), one frame through the
upscaler, median of 30 (`cargo test -p sharpsight-metal --release -- --ignored
upscale_speed`):

| ms a frame | 1280×720 in | 1920×1080 in |
|---|---|---|
| Sharpsight Normal, direct layers | 23.3 | 52.0 |
| Sharpsight Normal, Winograd middle layers (kept) | 16.3 | 36.8 |
| Sharpsight Ultra, direct layers | 35.8 | 81.1 |
| Sharpsight Ultra, Winograd middle layers (kept) | 34.4 | 77.3 |

The RTX 5070 Ti does Normal at 1920×800 in about 2 ms, so the M4 Pro is roughly 15 to 20
times slower here. 720p and below keep up with 24 and 30 fps video. With Winograd, Normal at
1080p fits 24 fps video's 41.7 ms (36.8 for the network, plus the
colour conversion, not timed here), with little to spare, and not 30 fps; Ultra at 1080p doesn't. In the
player, a 640×360 clip at Ultra took 9.9 ms of the 41.7 a frame has, and 9.3 with Winograd. The player turns the
upscaler off, saying why, once it's been slower than the frames for a second.

What the tuning found, one 48 -> 48 layer at 640×360 (the Normal network's grid at 720p;
9.6 GFLOP; its 9 layers together take 24 ms):

| Change | ms | What it shows |
|---|---|---|
| One 8-pixel block a SIMD group, 4 rows a threadgroup | 3.15 | about 3 TFLOPS |
| No activation loads (each SIMD group reads one place) | 3.03 | reading the activations costs little |
| No weight loads (one matrix reused) | 2.48 | weight loads cost about 20% |
| No loads at all | 2.42 | the matrix units' limit: about 4 TFLOPS |
| Dilation 1, 2, 4 or 8 | 3.15 each | not limited by cache misses |
| Half-float sums instead of float | no change | the M4 sums both at the same rate; half sums were 10 times less accurate (0.035) |
| Weights staged in threadgroup memory, shared by 4 to 16 SIMD groups | whole network 23.9 to 27.8 (against 23.3) | no gain: the weight loads were already cached |
| Two 8-pixel blocks a SIMD group (each weight matrix used twice) | about 2.9 (whole network 23.3 against 24.9) | the setting kept: 7% faster |
| Four blocks | 4 to 5 times slower | 24 float accumulators are too many registers, and they spill |

Things worth knowing for the next port:

- **Find the ceiling first.** Remove the loads (feed the multiplies from one place) and time
  what's left: that's the most any load tuning can give. Here it was 23%, so most ideas
  aren't worth trying.
- **The M4's SIMD group matrices peak at about 4 TFLOPS on 16 cores, whatever the
  precision.** Unlike GeForce cards, half-float sums gain nothing, so keep float sums.
- **Watch the register count.** One loop with a runtime trip count around the
  unrolled products (an optional skip input) stopped the compiler keeping the
  accumulators in registers, and the kernel ran 2 to 5 times slower. Calling a fully
  unrolled helper once per input fixed it.
- **Tuning knobs without rebuilding:** `SHARPSIGHT_METAL_TUNE="NN_BLOCKS=2 NN_GROUPS=4
  NN_ACC=half"` adds `#define`s before the shaders compile. The Rust side reads the same
  variable for the dispatch shape.

### Winograd convolutions on Metal (measured)

Winograd's F(2x2, 3x3) (Lavin and Gray, 2015) works out a 2x2 of outputs from a 4x4 of
inputs with 16 products a channel pair, where the direct layer has 36: 2.25 times fewer
multiplies. The weights are transformed once on the CPU (U = G g Gᵀ, stored as half floats,
`[element][in][out]`). The kernel (`nn_wino` in nnconv.metal) runs the middle layers (C ->
C with ReLU; the first and last layers stay direct) in three steps:

1. The threadgroup's threads transform 8 tiles' inputs (V = Bᵀ d B; only adds and
   subtracts) into threadgroup memory, four channels a thread with half4 loads.
2. Each SIMD group owns 2 of the output channels' 8-wide blocks. For each of the 16
   elements it multiplies V (8 tiles x C) by U (C x C) with 8x8 matrices, four elements at
   a time, and folds each product straight into the four outputs (Y = Aᵀ M A, as
   `thread_elements`, so the 16 products are never all held at once).
3. Bias, ReLU, half floats out.

Dilation fits without gaps: with dilation d a tile's samples are d apart, so tiles at d x d
offsets interleave (tile (bx, by) at offset (ox, oy) starts at (bx 2d + ox, by 2d + oy)).
A threadgroup takes 8 tiles of one offset, which sit 2d apart, a fixed stride. Dilated
layers ran at the same speed as undilated ones.

One middle layer (`cargo test -p sharpsight-metal --release -- --ignored layer_speed`):

| Layer | Direct | Winograd (kept) |
|---|---|---|
| 48 -> 48 at 640×360, dilation 1 | 2.93 ms | 1.94 ms |
| 48 -> 48 at 640×360, dilation 8 | 2.94 | 2.00 |
| 32 -> 32 at 1280×720, dilation 1 | 4.43 | 4.21 |
| 32 -> 32 at 1280×720, dilation 8 | 4.45 | 4.25 |

So the 48-wide layers (Normal) are 1.5 times faster, but the 32-wide ones (Ultra) only 5%.
Where the 48-wide layer's time went, before the inputs' transform was vectorised (2.11
ms then), from removing one part at a time: the matrix products alone 1.23 ms, the inputs'
transform about 0.57, the U loads about 0.49. Doing the transform four channels a thread
took it to 1.94. The products alone are 1.23 ms where 2.25 times fewer multiplies than
direct's 2.42 ms floor would give 1.08, so the products run near the matrix units' limit;
what's left is the transform and the loads, which direct layers didn't have.

Why 32 wide gains so little isn't settled. A likely part: the transform's work grows with
the channels but the products with their square, so at 32 channels the transform is a
bigger share, and each tile's matrix row is only 4 matrices deep. Not measured separately.

The knobs (`SHARPSIGHT_METAL_TUNE`, also read by the Rust side for the dispatch):

| Setting | 48 wide, d1 / d8 | 32 wide, d1 / d8 | |
|---|---|---|---|
| NN_WN=2 NN_WT=1 (kept) | 1.94 / 2.00 | 4.21 / 4.25 | |
| NN_WN=1 (one output block a SIMD group) | 2.01 / 2.05 | 4.33 / 4.33 | U reused less |
| NN_WT=2 NN_WN=1 (16 tiles a threadgroup) | 1.84 / 2.27 | 4.40 / 4.42 | faster undilated, slower dilated: a row's last threadgroups are part empty |
| NN_WT=2 NN_WN=2, or NN_WE=8 | far slower | | too many float accumulators: they spill |
| NN_DIRECT=1 | | | all layers direct, for comparison |

Accuracy: the inputs' transform is stored in half floats and its sums can be up to 4 times
an input, and U's entries are sums of weights. The worst difference from the float CPU
network went from under 0.003 to 0.0053 (Normal) and 0.0049 (Ultra), on output whose
detail is scaled by 0.125 before it's added, which is well under one 8-bit code. Pictures
look the same.

Lessons:

- **Count the transforms, not just the multiplies.** The 2.25 times fewer products
  became 1.5 times faster at 48 channels and 1.05 at 32: the transforms and the extra
  weight loads take back much of the saving, and more as channels get fewer.
- **Fold the products into the outputs as you go.** Keeping all 16 element products
  until the end needs 16 accumulators a block and spills; four at a time doesn't.
- **Time the dilated layers too.** A setting that won undilated lost at dilation 8 because
  threadgroups at the end of a row were part empty.

What's left for 1080p: Ultra at 1080p would need half the work again, from a narrower
network trained for Macs, or chips with more GPU cores (M4 Max has 2.5 times) or M5's
matrix units in the GPU cores (Metal 4's tensor API; the plan is roadmap.md's C3). F(4x4,
3x3) cuts the multiplies 4 times but its transforms are bigger and its accuracy in half
floats worse; not tried. On M1 to M4 nothing else in the GPU is expected to help: the
tensor API runs there without matrix units, reportedly slower. The Neural Engine (Core ML)
is untried.

### The rest of the player on Metal (measured)

Most of these were timed while macOS's own work (the locked screen's moving Aerial
wallpaper and photo analysis) kept the GPU 30 to 96% busy at times, so they're upper
bounds; the deinterlacer's were timed with it idle.

**The luma networks** (denoise, motion deblur, skin texture; `luma.rs` and `luma.metal`)
use the same layers as the upscalers. One 1080p frame, median of 30 (`cargo test -p
sharpsight-metal --release -- --ignored luma_speed`): denoise and deblur 19.15 ms each (at
half size, from three frames), skin texture 14.28 ms. One of them fits 24 fps video with
the conversion; two together don't at 1080p.

**The deinterlacer** (`deint.rs`, `deint.metal`) is the CUDA kernels ported line for
line; the networks' weights are the same CUDA headers, compiled into the Metal library
after `#define __constant__ constant`. Warp votes became `simd_sum` and a threadgroup
sum; the 64-bit frame difference is two 32-bit atomics with the carry added by hand
(Metal has no 64-bit atomic add). Fully unrolling the networks' loops over their inputs, as
the CUDA source does, made Metal 13 times slower (register spills), so only the loops over
hidden units are unrolled. VideoToolbox won't decode interlaced H.264, so those clips
decode on the CPU.

GPU time a field, all three planes, noise input so every pixel counts as moving (the worst
case; `cargo test -p sharpsight-metal --release -- --ignored deint::tests::speed`):

| Mode | 720×480 | 1920×1080 |
|---|---|---|
| Edge search | 1.09 ms | 5.9 |
| Learned, one field | 1.47 | 8.1 |
| Temporal with motion search, as ported (a thread a sample) | 3.36 | 19.1 |
| Temporal with motion search, on matrices (kept) | 2.34 | 13.3 |
| of which the motion search | 0.44 | 2.6 |
| of which the chroma planes (edge search) | 0.41 | 2.0 |
| Measurements, a picture | 0.07 | 0.33 |

At 59.94 fields a second a field has 16.7 ms, which the port missed at 1080i and the
matrix version makes. The temporal network's first layer is 182 inputs into 48 sums a pixel
(a gate's 32 hidden units and 16 experts' predictions), so for a group of pixels it's a
matrix product, run on the SIMD group matrices as the upscaler's layers are (`bwdif_t`;
within one 8-bit code of the port on 99% of samples, `bwdif_t_matches_bwdif`). How it got
there, at 1080i:

| Version | ms a field |
|---|---|
| The port: a thread a sample, float sums, weights from constant memory | 19.6 |
| 32 pixels a SIMD group, all their inputs in threadgroup memory first | 24.4 |
| 32 pixels, 8 inputs at a time, all 32 pixels' sums in registers | 41 |
| 16 pixels a SIMD group, 8 inputs at a time, each lane reading its own | 19.3 |
| The 16 pixels' rows read into threadgroup memory once, inputs made from them | 15.8 |
| Each input's place in those rows looked up, not worked out | 13.8 |
| The motion search's half samples made once, not in its inner loop | 13.3 |

Taking parts out of the 19.3 version showed the products at about 6.6 ms (the network's 18
GFLOP a field at the matrix units' 4 TFLOPS would be 4.6) and the inputs' gathering at
about 6: the products weren't the problem. Lessons:

- **Threadgroup memory limits how many SIMD groups run at once.** 23.5 KB a threadgroup
  left too few to hide the device reads, and the gathering ran three times slower than in
  the thread-a-sample kernel.
- **24 matrices of float sums spill, again** (as in the upscaler): 16 pixels (12 matrices)
  is the most a SIMD group can keep.
- **A dead-code trap when timing.** Taking the products out let the compiler drop the
  inputs' gathering too (nothing read the tile), so that measurement meant nothing.
- **Neighbouring pixels share their inputs.** A SIMD group's 16 samples are one 16x16
  block's, so they share a motion vector and their windows overlap: about 500 samples
  read once serve 16 × 182 inputs.
- **Integer division costs.** Working out each input's place from its index (divisions by
  constants) took 2 ms of 15.8; a 184-entry table in threadgroup memory removed it.
- Bigger steps (16 to 64 inputs between barriers) were slower, and 1 to 4 SIMD groups a
  threadgroup made no difference.

**Decoding with VideoToolbox.** FFmpeg's `videotoolbox` device decodes to CVPixelBuffers,
which are mapped (`av_hwframe_map`, falling back to a copy) and read from shared memory as
any CPU frame is: on Apple's chips there's no copy across a bus to save, so the pictures
aren't handed to Metal as textures. H.264 comes as NV12, 10-bit HEVC as P010 (the samples
in the top bits). Decoding alone (`cargo run -p sharpsight-media --release --example
probe`), on generated clips:

| Clip | VideoToolbox | CPU (all cores) |
|---|---|---|
| 1080p H.264 | 236 fps | 2447 |
| 1080p 10-bit HEVC | 750 | 502 |
| 1080p H.264 with heavy grain (CRF 18) | 66 | 238 |
| 4K PQ HEVC | 335 | 440 |

So the CPU is faster at H.264 and VideoToolbox at HEVC, but both are far beyond real time,
and VideoToolbox leaves the CPU free. The player uses it for everything it can decode. 4K
PQ HEVC then played at 24.1 of 24 fps with 11.1 ms of GPU time a frame (9.9 converting and
tone-mapping).

**The HDR measure** (`measure_pq` in convert.metal) finds each frame's brightest signal
from 8x8 blocks, sampling every other pixel, with `simd_max` and one atomic max a SIMD
group (floats compared as their bits, which orders positive floats). A generated mid-grey
PQ clip measured 0.5023, which is 94 nits, as it should be.

**Our own frame generation** (`interp.rs`, `interp.metal`) replaces NVIDIA's optical flow
hardware with a pyramid search: 8x8 patches, inverse-compositional Gauss-Newton (Lucas and
Kanade's method with the template's gradients worked out once) on mean-normalised
patches, starting from the coarser level's flow doubled; then a dense field, each pixel
weighting the patches over it by how well they matched. The in-between frames are made
by the CUDA build's blend, ported. Flow both ways for one 1080p pair, and how far off a
known move it was (value-noise test scene, `flow_finds_known_motion`):

| Effort | Finest level, patch step, iterations | ms (both ways) | Error |
|---|---|---|---|
| Low | half size, 4, 6 | 0.7 to 0.9 | |
| Medium | full, 4, 8 | 1.6 to 1.9 | 0.03 to 0.10 px for moves up to (−41, 12.5) |
| High | full, 2, 12 | 3.3 to 3.7 | |

NVIDIA's hardware was 0.02 to 0.19 px off on the same kind of test. In the player, 24 fps
video at 60 Hz showed about 51 pictures a second with about 9 ms of GPU time a frame. It
dropped about 10 a second, but so did the same video at 60 fps with frame generation off,
on an offscreen window with the GPU busy elsewhere. That was the offscreen window: in a
real window on an unlocked screen, 24 fps 1080p with frame generation (Medium) showed 60.1
pictures a second at 10.8 ms of GPU time and dropped 2 in 12 s; 60 fps 1080p without it
dropped none, at 3.2 ms; and 1080i deinterlaced to 59.94p dropped none, at 6.8 ms.
Measure drops in a real window only. (The first real-window run also found a crash in
render.rs: egui's new textures were only uploaded after the surface was acquired, so a
skipped frame lost them and the next delta updated a texture that didn't exist. They're
now applied before acquiring, and textures to free are freed on the early returns too.)

Lessons:

- **Metal pads a nested struct to its own alignment.** A struct of arguments holding a
  struct with pointers is padded to 8 bytes after the inner struct, and the Rust side has
  to pad the same (`Args::end_struct`). Before that the in-between frames were wrong by
  125 codes; after, exactly halfway.
- **Don't test flow on a repeating pattern.** A test scene of stripes failed at large
  moves because a shift by one period matches as well as the true one: the scene was
  wrong, not the search. Value noise has one right answer.
- **On Apple's chips, map the decoder's frames, don't upload them.** The memory is shared,
  so mapping a CVPixelBuffer costs little: at 4K the player's upload stage was 1.3 ms.
- **Check the GPU's idle before timing,** with `ioreg -r -d 1 -c IOAccelerator` ("Device
  Utilization %"). Another program's work doesn't show up in Metal's own timings except as
  slower kernels.

## Open questions

The plan for what to try next, in order, is in [roadmap.md](roadmap.md).

- **Detail that comes and goes between frames with VSR.** VSR works one frame at a time,
  so fine detail can be there in one frame and gone in the next. Blending in our
  upscaler makes it steadier; a steadier on VSR's output, even with the frames lined
  up, didn't (above).
- **Our upscaler trained on HDR.** It works on PQ as it is, but gains less than on SDR
  (above).
- **The upscaler at 1080p on Macs.** With Winograd layers Normal just fits 24 fps on an M4
  Pro; Ultra needs half the work again (above): a narrower network, F(4x4, 3x3), or Metal
  4's tensor API on M5. Why Winograd gains so little on 32-wide layers is open.
- **Real footage for scoring.** Everything here is made from clean frames, so there's
  ground truth. Checking on real phone and streaming video would need a different kind of
  scoring, such as no-reference measures or people's judgement.
