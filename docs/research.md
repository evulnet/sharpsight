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

## Skin texture (shipped, beta)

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

## Motion blur: our own network (shipped, beta)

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

**Next, for whoever picks this up:**

- Align the neighbouring frames by optical flow before the network sees them, rather than
  making it find the motion.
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
  steadiness rather than at sharpness.

## Open questions

- **Detail that comes and goes between frames with VSR.** VSR works one frame at a time,
  so fine detail can be there in one frame and gone in the next. Networks that see the
  neighbouring frames (as our deinterlacer and deblur do) are the way to fix it.
- **A trained upscaler of our own.** Anything run every frame in a player has a budget of
  a few milliseconds at 4K output, and VSR has NVIDIA's training data and dedicated
  paths. Beating it on clean sources is a big project. Beating it on *steadiness* and
  *real detail*, by using the neighbouring frames, is the more promising angle.
- **Real footage for scoring.** Everything here is made from clean frames, so there's
  ground truth. Checking on real phone and streaming video would need a different kind of
  scoring, such as no-reference measures or people's judgement.
