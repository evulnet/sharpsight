# Training the deinterlacing networks

These scripts train the two networks in `crates/ss-cuda/kernels/deint.cu` and write
their weights as the CUDA headers it includes. They need Python with PyTorch (CUDA),
NumPy, and FFmpeg.

Progressive frames from the Blender Foundation's open movies (CC BY 3.0,
© Blender Foundation, www.blender.org) are made interlaced. Each network then learns the
rows that were taken out. Put the films in `$DEINT_TRAIN_DIR/src` (by default
`deint-train-data/src`):

- `Sintel.2010.1080p.mkv`
- `tears_of_steel_1080p.mov`
- `bbb_sunflower_1080p_60fps_normal.mp4`

Set `FFMPEG` and `FFPROBE` if they aren't on the PATH. The first run extracts frames and
motion into `frames/`, which takes a while. A GPU with 16 GB is enough.

1. The spatial network (`deint_nn.h`):

       python train_deint.py --name moe6x17

2. The temporal network (`deint_nnt.h`). It needs the spatial one only to compare
   against. Train it, then fine-tune it with moving gratings mixed in:

       python train_deint_t.py --name tq32
       python train_deint_t.py --name tqg32 --init tq32 --synth 400 --steps 15000 --lr 1e-3

Copy `out/moe6x17.h` to `kernels/deint_nn.h` and `out/tqg32.h` to `kernels/deint_nnt.h`,
then rebuild the kernels (`scripts/build-kernels.ps1`).
