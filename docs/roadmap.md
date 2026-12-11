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

## Progress, 9 December 2026

- **A3, training that doesn't die:** every training script now prints how much the
  network changes the picture and stops if it's under 0.05 of a code at step 2000 (the
  first check, on the last layer's weights, missed a network that was nearly dead). The
  deblur trainer has `--leaky`, a leaky ReLU that eases to a plain one by halfway, so
  units that go quiet early can come back. With both, the denoiser (B1) learned after dying twice.
- **B1, denoising:** shipped as a beta slider. On sensor noise it's +4.3 dB in the player,
  twice VSR's Denoise, and 1.3 dB over the best FFmpeg denoiser overall: past the bar.
  The frames aren't lined up yet (next to try), and it takes some film grain off and
  softens clean video a little, so a grain mode and a noise-level guess are still to do.
- **A1 / B4, the bitrate ladder and Auto:** done. Streaming never beat Standard, down
  to 0.04 bits a pixel, so Auto no longer picks it; the Standard to HighBitrate line
  moved from 0.3 to 0.5 (as H.264), and HEVC counts 1.4 times H.264, not 1.6.
  Estimating damage from the picture is still to do.
- **B2, upscaler at 4K and in HDR:** 4K was never too slow: 1080p in takes 6.1 ms Normal
  and 9.7 ms Ultra, within a 60 fps frame. HDR is done: it upscales PQ as it is, and
  still beats VSR in PQ (45.88 Ultra, 45.45 Normal, 45.35 VSR). The kernel's speed-up
  (loads, not products) and a learned blend are still to do.
- **B5, stabilisation:** shipped as a beta slider, without flow: block matching on a
  small copy of each frame, on the CPU. It takes out about three quarters of a test
  shake. Turns aren't corrected.
- **B3, deblur v2:** stopped for now. Lined-up frames gave nothing where it moves
  (29.16 against 29.19) and cost 0.9 dB on still parts; the leaky start gained 0.03 dB.
  Both are under the bar (+0.3 dB). A longer window and a perceptual loss are left.
- **B6, frame interpolation:** not started; it needs good flow on the GPU (A2) first.

Details and numbers for all of these are in [research.md](research.md).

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

- **4K output:** measured at 6.1 ms Normal and 9.7 ms Ultra for 1080p in: it fits 60 fps.
  Faster would still help next to VSR; the kernel is bound by its loads, so tiles in
  shared memory and larger tensor-core products are the next step.
- **HDR:** done (PQ as it is); a network trained on HDR video would gain more.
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

**Plan:** motion from the GPU's optical flow hardware (`oflow.rs`, both ways, with its
match cost), on a grey copy at 1080p or below; a small network at half or quarter size
takes both frames moved to time t, the motion, the costs and t, and gives a correction to
the motion and a mask of which frame to trust; a full-size kernel moves and blends. Where
the motion's bad everywhere, no in-betweens for that gap. It replaces only the call for
"the frame at t": the engine's timing, scene cuts and variable frame rates stay. Steps:
(0) bindings, done; (1) flow in the engine-test, timed and checked on known motion;
(2) the training set (three- and four-frame groups, the hardware's flow saved with them)
and a version without a network; (3) the network; (4) into the player as a
"Sharpsight / NVIDIA" choice, with 16-bit HDR and export.

**Status:** steps 0 to 2 and 4 done in the player (the version without a network: the
hardware's flow is within 0.2 dB of OpenCV's DIS). Step 3 tried and not shipped: the
first network (i32) scored 0.5 dB below the baseline held out (docs/research.md). Next
tries: a wider net, whole frames, or a better flow as the teacher.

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
- **No wait the first time after installing:** the GPU code ships as PTX, which the driver
  compiles to its own on first use and keeps in its cache, keyed by the code. So the
  first video after installing or updating, with the networks on, shows nothing for about
  8 seconds (RTX 5070 Ti; measured with an empty cache). Shipping each kernel compiled
  for the common GPUs too (sm_75, 86, 89, 120, in one fatbin with the PTX for the rest)
  would remove that. The download grows by the extra copies.

## Macs

The Mac version (`crates/ss-metal`, macOS on Apple silicon only) runs the same trained
networks on Metal. Done: playback, and the upscaler on Metal, with Winograd middle layers
(research.md, "the networks on Apple's Metal"). On an M4 Pro, Normal keeps up with 24 fps
1080p (36.8 ms of 41.7), Ultra up to 720p. Nothing here changes the Windows and Linux
builds, and nothing NVIDIA's (RTX Video, TrueHDR, its frame generation) comes to Macs.

### C1. The other networks on Metal (M)

Denoise, motion deblur, skin texture and the deinterlacer are the same kind of network
(32 channels, dilated 3x3 layers), so they run on the same layer kernels; each needs its
input packing and output blend ported, and a match against a CPU float version, as the
upscaler has. Then Steady shaky video and the colour-edge pass. **Done when** each matches
its CPU version and the player's numbers say what each costs on an M4 Pro.

**Progress:** denoise, motion deblur and skin texture run on Metal (at 1080p 19.2, 19.2
and 14.3 ms a frame on a busy M4 Pro), as do Steady shaky video and the colour-edge pass.
The deinterlacer and inverse telecine run on Metal too, the temporal network on SIMD
group matrices: 13.3 ms a 1080i field with everything moving, inside the 16.7 a field
has (the straight port took 19.6).

### C2. VideoToolbox and the rest of the player (M)

Decoding on the media engine (CPU decoding manages 1080p, not 4K HDR), subtitles
(libass, loaded at run time as on Linux), thumbnails, the HDR measure, and a signed
.app. Frame generation from Apple Vision's optical flow, or our
own flow, in place of NVIDIA's. **Done when** 4K HDR plays at full speed and the .app runs
on a Mac that never had the tools installed.

**Progress:** VideoToolbox decoding (4K PQ HEVC plays at 24.1 of 24 fps), the HDR measure,
thumbnails, and frame generation from our own optical flow (a pyramid search on the GPU,
0.03 to 0.10 px off, 1.6 to 1.9 ms both ways at 1080p on Medium) are done. Styled
subtitles work with Homebrew's libass (also looked for in MacPorts' folders and the
app's own), fonts from Core Text. A beta .app (1.1.0-beta.1) ships its own FFmpeg (LGPL,
built from source) and libass, signed ad hoc: it runs on a Mac without the tools, but
isn't notarised. The Developer ID signature is left for later.

### C3. The networks on M5's matrix units, Metal 4's tensor API (M to L), the 1080p and 4K answer

**Evidence:** on an M4 Pro the layers already run near the limit of the GPU's SIMD group
matrices (about 4 TFLOPS on 16 cores, the same for half and float sums), and Winograd took
2.25 times fewer multiplies to 1.5 times faster at 48 channels and 1.05 at 32. So Ultra
at 1080p, and anything at 4K, needs faster hardware, not more tuning. M5 (and A19) put
matrix units in each GPU core ("neural accelerators"), reached only through Metal 4's
tensors: Metal Performance Primitives' `matmul2d` on cooperative tensors, inside our own
shaders. Others report about 3 times faster matrix products on M5 than SIMD group
matrices.

**What to build:** a third kernel for the middle layers, chosen at start-up on M5 and
newer. Each layer is already matrix products (for direct layers, pixels x input channels
times input channels x output channels, once a tap; for Winograd, tiles x C times C x C,
once an element), so the plan is the same tiling with `matmul2d` in place of
`simdgroup_multiply_accumulate`. Try it on the direct layers first (simpler, 36 products
a pair, but with the units' speed they may beat Winograd), then on Winograd. Keep the
check against the CPU network, and time each layer as research.md does.

**Older chips:** assume nothing helps. The same tensor operations run on M1 to M4 but
without the units, and one report has `matmul2d` 25 to 30% slower than hand-written SIMD
group matrices on an M2. So the tensor kernel is used only where a probe shows it faster,
with SIMD group matrices and Winograd kept for M1 to M4. The only other hardware on those
chips is the Neural Engine, reached through Core ML: a separate unit that could run beside
the GPU, but it decides itself what it runs (unsupported layers fall back to the GPU or
CPU), takes a whole network rather than our kernels, and others' results put it from a
little slower than the GPU to a little faster. Worth one experiment (the Normal upscaler
exported to Core ML, timed on an M4 Pro) before any commitment; not planned.

**Needs:** an M5 Mac to test on; Metal 4 (macOS 26 or newer) for the tensor API, which the
runtime shader compile needs too. **Done when** Ultra keeps up with 24 fps 1080p on an M5
Pro, or the measurements say why not. **Stop if** `matmul2d` can't take our strided,
padded channel layout without copies that cost more than the units save.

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

The Mac items (C1 to C3) go alongside these, in their own order: C1, C2, then C3 once
there's an M5 to test on.

## Questions to settle on the way

- **NVIDIA's Optical Flow SDK:** settled. The hardware's library comes with the driver
  (nvofapi64.dll, libnvidia-opticalflow.so.1) on RTX 20 and newer; the 2.0 interface
  headers are BSD-3, and `crates/ss-cuda/src/oflow.rs` declares them itself, so nothing of
  the SDK is shipped. Grids of 1 and 2 pixels need RTX 30 or newer (Turing: 4). Newer SDK
  versions (two-way flow in one call) come under NVIDIA's SDK licence; two runs, one each
  way, do without.
- **Sintel's ground-truth flow** and any no-reference measure: their licences.
- **The VSR licence:** anything trained must never see VSR's output; that includes a
  learned blend (B2).
- **HDR everywhere:** each feature needs its HDR answer before it leaves beta.
