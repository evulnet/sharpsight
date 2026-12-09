# Training Sharpsight's own upscaler

The upscaler in the player (the Sharpsight source type, beta) comes from these scripts.
So does the steadier that was tried on VSR's output. See
[docs/research.md](../../docs/research.md) for the results and what's left to try.

They need Python with PyTorch (CUDA) and NumPy, and FFmpeg with NVENC. They use the
benchmark's data and scoring, `../upscale-bench/`, in `$UPSCALE_BENCH_DIR`.

1. Training data. Tears of Steel's training runs (the benchmark's test runs are held out)
   are made in more kinds than the test's: nearly lossless, a middle bitrate, a stream
   (H.264) and a low-bitrate HEVC. Each is shrunk with a randomly chosen filter (Lanczos,
   bicubic, spline, area or bilinear), so the network doesn't learn just one:

       python ../upscale-bench/make_lowres.py --runs RUNS.json --train

   Then more, from Sintel and Big Buck Bunny (CC BY 3.0, © Blender Foundation,
   www.blender.org): runs without cuts, evenly spaced through each film, scaled to 960
   wide as the originals:

       python make_extra.py train-sintel SINTEL.mp4 --runs 80
       python make_extra.py train-bbb BBB.mp4 --runs 50 --fps-half

2. Train, apply to the test runs, and score:

       python train_upscale.py --name u48 --width 48 --steps 60000
       python train_upscale.py --name u48 --apply
       python ../upscale-bench/score.py clean dir:$UPSCALE_BENCH_DIR/out-u48-clean ...

   The network sees the luma of the frame and the two before it, at half the low-res size
   (each 2x2 of samples, three frames, as 12 channels). It runs seven dilated 3x3 layers
   and gives each half-size sample's 4x4 of the 2x picture, added to a bicubic upscale.
   `--unshuffle 1` works at full size instead, at four times the cost. `--skip` adds the
   first layer's output to the last one's input. `--scale 1` trains a same-size clean-up
   to run before another upscaler.

3. Into the player: the weights as a header for `crates/ss-cuda/kernels/upscale.cu`.
   It's compiled twice with `nvcc -ptx -arch=compute_75 -O3`: as it is, for the Normal
   level's half-size network (`upscale_nn.h`, to `upscale.ptx`), and with
   `-DUPSCALE_FULL` for Ultra's full-size one (`--unshuffle 1`, `upscale_full_nn.h`, to
   `upscale_full.ptx`):

       python train_upscale.py --name u48 --header
       copy out/u48.h ../../crates/ss-cuda/kernels/upscale_nn.h

   `cargo run --release -p sharpsight-cuda --example upscale_check IN.rgb W H OUT.rgb 1.0
   [full]` runs the kernels on three frames, to compare with the PyTorch network's output.

`train_steady.py` trains a steadier for any upscaler's output (from the upscaled frame and
the two before it), and with `--ours NAME` a blend of that and our upscaler. It is never
trained on another upscaler's output. What it learns from is made here, from bicubic plus
the true detail at a strength that wanders from frame to frame, with made-up detail that
comes and goes.

`flow.py` is a simple optical flow (block matching on a three-level pyramid, with a
sub-pixel step), written so a CUDA port could match it exactly. `--align` lines the two
earlier frames up with the last before the network sees them. It made no difference
(see `docs/research.md`), so the player doesn't do it. `mc_check.py` tests alignment on
its own: on synthetic flicker it compares hand-made steadiers with and without it, and
with `--apply DIR --k K --tag T` it writes an aligned steadier's output on upscaled runs
(to `DIR-mcT`) for `score.py`.
