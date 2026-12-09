# Training the motion deblurring network

The network in the player (motion deblur, beta) is from these. See
[docs/research.md](../../docs/research.md) for the results and what's left to try.

A long shutter (a phone's in low light, or a camera set slow) smears anything that moves.
These scripts make motion-blurred versions of a film's sharp frames, train a small network
to take the blur back off, and score it. The scores look at what's really recovered, not
only at how sharp the result looks.

They need Python with PyTorch (CUDA), NumPy, OpenCV (for DIS optical flow) and FFmpeg (an
LGPL build will do, with NVENC for the HEVC encodes). Data goes in `$BLUR_TRAIN_DIR` (by
default `blur-train-data`).

1. Tears of Steel's lossless 1080p frames (CC BY 3.0, © Blender Foundation,
   mango.blender.org) in `$TOS_PNG`. `../texture-train/fetch_frames.py` fetches them
   (about 38 GB). The 1080p film is `$TOS_FILM`.

2. Runs of 32 frames: mostly ones that move, some that don't (so the network learns to
   leave still pictures alone). Every fifth shot is kept for testing:

       python find_motion.py

3. The blurred versions: each frame averaged in linear light along each pixel's path over
   a longer exposure (from optical flow to the frames either side), with camera shake in
   half the runs, then HEVC at a phone's bitrate:

       python blur.py --runs all

4. Train and apply to the test runs (the player's: width 32, from the frame and the two
   before it):

       python train_deblur.py --name c32 --causal --steps 40000
       python train_deblur.py --name c32 --apply

5. Score (the columns are described at the top of `score.py`):

       python score.py phone dir:blur-train-data/out-c32

6. Into the player: the weights as `crates/ss-cuda/kernels/deblur_nn.h`, then the kernels'
   PTX rebuilt (`scripts/build-kernels.ps1`). `deblur_check` (an example in
   `crates/ss-cuda`) runs them on three raw frames, to compare with the network here.

       python train_deblur.py --name c32 --header
