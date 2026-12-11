# Frame interpolation: data, a baseline, and scoring

Sharpsight's own frame interpolation (docs/roadmap.md, B6) takes its motion from the GPU's
optical flow hardware (`crates/ss-cuda/src/oflow.rs`), both ways, and makes each
in-between by moving both frames along it and blending. These scripts make the groups of
frames to learn and score on, score ways of making in-betweens against the film's real
frames, and check the player's kernel against the NumPy version. A network that corrects
the motion and decides which frame to trust where comes next; it has to beat the baseline
here.

They need Python with NumPy and OpenCV. Data is the deblur scripts' (`$BLUR_TRAIN_DIR`,
Tears of Steel's frames in `$TOS_PNG`; see ../blur-train/README.md): its runs of 32 frames,
every fifth shot held out.

1. The groups, and the frame pairs whose flow is wanted:

       python groups.py

   Threes (the middle frame predicted from the outer two, t = 1/2) and fours (the inner
   two from the outer two, t = 1/3 and 2/3). Gaps are two and three frames of 24 fps (83
   and 125 ms), wider than playback asks (24 fps on a 60 Hz screen: 42 ms), so scores
   read low; they're for comparing methods.

2. The hardware's flow for those pairs (needs the GPU, once):

       sharpsight flow-test --pairs $BLUR_TRAIN_DIR/interp/pairs.txt --frames $TOS_PNG --out FLOWS

3. Score:

       python score.py [--methods repeat,blend,dis] [--hw FLOWS] [--limit N]

   `repeat` is no interpolation; `blend` mixes the frames; `dis` and `hw` are
   `interp.py`'s interpolation on OpenCV's DIS flow (a stand-in) and on the hardware's.
   PSNR of luma over the frame, and over the edges of moving things only (where it goes
   wrong), by t.

4. The player's kernel (`crates/ss-cuda/kernels/interp.cu`) against `interp.py`, on the
   same frames and flow:

       sharpsight flow-test --interp A.png B.png --t 0.5 --png gpu.png
       python check_gpu.py A.png B.png gpu.png FLOWS/a_b.npy FLOWS/b_a.npy 0.5

`sharpsight flow-test` on its own checks the hardware on generated pictures whose motion is
known (shifts, a zoom, a rotation, a block moving over a background) and, with `--time`,
times it at 720p, 1080p and 4K at each effort and grid.
