# Research roadmap

What to try next on Sharpsight's picture, in order, and why. Each item has the evidence
behind it (from [research.md](research.md)), what to build, how we'd know it worked, and
when to stop. The ground rules in research.md still apply: free material only, make the
damage from clean frames, score match and steadiness as well as sharpness, and no GPL
code. Nothing may be trained on VSR's output (NVIDIA's licence); scoring against it is
fine.

Effort is rough: **S** is a day or so, **M** a few days, **L** a week or more.

## What we've learned so far, in four lines

1. **The neighbouring frames carry most of what's missing.** The temporal deinterlacer
   beat the spatial one by 2.7 dB, and the deblur that sees three frames recovers real
   detail where VSR's only sharpens.
2. **Sharpening isn't recovery.** VSR's deblur and Denoise, and every sharpener, raise
   strength and lower match. Match, PSNR on still parts and steadiness catch it.
3. **Our small networks can match VSR at upscaling, and the blend beats both.** Ultra
   is level with VSR's best (0.921 against 0.922 match clean), and half and half is
   better than either (0.931 clean, +0.7 dB on VSR; +0.2 dB streamed).
4. **Temporal isn't automatically better.** A steadier on VSR's output learned nothing
   without aligned frames, and made almost no difference with them (+0.05 dB, steadiness
   unchanged), because VSR's frame-to-frame variation isn't random noise that averaging
   removes. Each temporal idea has to be tested, not assumed.

Two recurring training failures are worth fixing once for all: networks that go dead and
output their input (the deblur with doubled reach, the steadier), and networks that
settle on the cautious average (L1 on the deblur).

## Phase 0: done

- **Round 3:** lining the upscaler's earlier frames up first made no difference, so the
  flow goes on the GPU when the denoiser (B1) needs it, not before.
- **The blend in the player** beats VSR alone (+0.2 dB clean, +0.1 streamed, and
  steadier), though by less than the PyTorch mix. It stays beta and off by default until
  people have judged it on real video (A1).

## Phase 1: shared foundations

### A1. Better scoring (M)

Everything downstream depends on it.

- **The bitrate ladder** (already planned): the runs at about eight bitrates, 0.03 to
  1 bit a pixel, in H.264, HEVC and AV1. It calibrates Auto, and it gives every item
  below a low-bitrate end to be tested on, where the current single "streamed" version
  is one point.
- **Noise and grain sets:** sensor noise made in linear light (Poisson-Gaussian, a range
  of ISOs), film grain, and both after compression. B1 needs it, and it shows whether
  the upscaler and deblur break on noisy input.
- **Real footage, scored without ground truth:** pick a no-reference measure or two
  (licence-checked), and check they rank our made-up cases the way the real scores do
  before trusting them on real video. Then a small blind A/B protocol with people, for
  the decisions numbers can't settle (texture, the blend's default).
- **HDR:** nothing is scored in HDR yet, and our upscaler and blend are SDR only. A PQ
  version of the test runs is the start.

### A2. Optical flow on the GPU (M)

A CUDA port of `scripts/upscale-train/flow.py`, the same algorithm, so training and the
player agree. Shared by B1, B2, B3, B5 and B6.

- **Accuracy:** the flow's error where the true motion is known. Sintel's ground-truth
  flow is the obvious set (check its licence first), and the generated clips' known
  motion is free.
- **Budget:** under half a millisecond at 1080p.
- **Against NVIDIA's Optical Flow SDK:** better vectors and close to free on RTX's
  flow hardware. Check its licence, Linux support and the GPUs it runs on before
  depending on it. Ours stays as the fallback either way.
- **Trust:** each vector needs a confidence (the matching cost, and whether the flow
  back agrees), because every use below has to know where not to believe it.

### A3. Training that doesn't die (S)

- Residual (skip) connections as the default, so deeper or further-reaching networks
  still learn.
- A check in every training script that stops and says so when the output has become the
  input, rather than finishing 50k steps of nothing.
- A perceptual or adversarial term, tried carefully (the skin texture's discriminator is
  the model) to get past the cautious average. Match is the guard: if it falls, it's
  become a sharpener.

## Phase 2: features, most promising first

### B1. Motion-compensated denoising (L), the recommended next project

**Why:** this is the case aligned averaging is made for: noise and grain really are
random from frame to frame, while the detail stays put once frames are lined up. VSR's
Denoise cost 1.8 dB on clean video, so there's room.

**Build:** align the last few frames (A2, causal so the player needn't wait), then a
small network that weighs each aligned frame per pixel by how far to trust it, and
corrects what's left. A grain mode that keeps some grain on purpose, since removing all
of it from film isn't what people want.

**Score:** PSNR, match and flicker on the noise sets (A1); PSNR on still parts must not
fall. Against VSR's Denoise and FFmpeg's LGPL denoisers (temporal averaging, 3D FFT,
non-local means).

**Stop if:** it can't beat the best FFmpeg denoiser by 1 dB at the same match, within
2 ms at 1080p.

### B2. Our upscaler, round 4 (M)

Round 3 showed aligned frames don't help it, so the open questions are speed and HDR.

- **4K output:** 1080p to 4K is about 5.4 times the pixels of the test runs, which would
  be about 6 ms for Normal and 9 ms for Ultra at today's speed: too slow for 60 fps.
  Needs the tensor-core layout the skin texture and deblur use, fewer layers at full
  size, or doing only the luma at full size.
- **HDR**, so Ultra and the blend aren't SDR only.
- **Learn the blend instead of fixing it:** a per-pixel mix chosen by our network from
  the source alone (it may not learn from VSR's output, so the mix has to be predicted
  from the input, then scored against the ground truth).

**Stop if:** it can't keep the blend's gain (+0.7 dB clean, +0.2 streamed) at 4K within 5 ms.

### B3. Motion deblur v2 (M)

The deblur notes already say what to try: align the neighbouring frames first, take a
longer window, and use residual connections so the doubled reach doesn't die (A3). The
flow also tells each pixel which way and how far it was smeared, an input the network
doesn't have today.

**Score:** the blur set's PSNR where it moves (today 29.18 in the player); still parts
must stay above 45 dB. **Stop if:** under +0.3 dB where it moves.

### B4. Calibrated, smarter Auto (S to M)

- Replace the guessed thresholds with the bitrate ladder's measured crossovers (A1). The
  streamed set already suggests the Streaming threshold is too high.
- Estimate the damage from the picture (blocking, banding, noise level), not only the
  bitrate, so a re-encoded low-resolution source is caught.
- Once flow is on the GPU: how much the scene moves, to spend the budget on detail when
  it's still and on steadiness when it moves.

**Score:** Auto's choice against the best fixed choice per run, on the ladder.

### B5. Stabilisation (M)

For handheld and phone video. The camera's motion comes from the flow (A2), is smoothed,
and each frame is shifted and cropped. The blur set's camera shake is a ready-made test.

**Score:** jitter left against the shake put in, and how much is cropped. A user setting,
never on by default.

### B6. Frame interpolation (L)

Smoother motion, such as 24 fps panning on a 60 Hz screen, on GPUs where NVIDIA's frame
generation isn't available. The hard part is what's hidden in one frame and shown in the
other, where the flow's confidence (A2) decides between the two frames.

**Score:** leave out every other frame of the test runs and predict it; PSNR, and above
all how it looks at the edges of moving things. **Needs** good flow first, so after A2
and probably after the NVIDIA SDK question is settled.

### B7. Smaller items

- **Deinterlacer with dense flow:** swap its block motion for A2's, and see how much of
  the 36.87 dB ceiling moves. Cheap once A2 exists.
- **Compression clean-up that stays steady:** the clean-up before VSR was worth only
  0.1 dB on the streamed set, so only worth another look at the ladder's low end, for
  blocking and banding moved along the motion.
- **Skin texture over time:** its texture is made fresh each frame. Seeing the frame
  before (aligned) could keep it steadier still on moving faces.

## Order

| | Item | Effort | Depends on |
|---|---|---|---|
| 1 | A3 training that doesn't die | S | |
| 2 | A1 bitrate ladder and noise sets | M | |
| 3 | B4 calibrated Auto | S | A1 |
| 4 | A2 flow on the GPU | M | |
| 5 | B1 motion-compensated denoising | L | A1, A2 |
| 6 | B2 upscaler round 4 (4K speed first) | M | |
| 7 | B3 deblur v2 | M | A2, A3 |
| 8 | B5 stabilisation | M | A2 |
| 9 | B6 frame interpolation | L | A2, the SDK question |

## Questions to settle on the way

- **NVIDIA's Optical Flow SDK:** licence, redistribution, Linux, which GPUs.
- **Sintel's ground-truth flow** and any no-reference measure: their licences.
- **The VSR licence:** anything trained must never see VSR's output; that includes a
  learned blend (B2).
- **HDR everywhere:** each feature needs its HDR answer before it leaves beta.
