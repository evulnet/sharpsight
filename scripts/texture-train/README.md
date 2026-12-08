# Training the skin texture network (experimental)

Phone cameras' noise reduction takes the fine texture off skin before the video is even
encoded, so faces come out waxy. These scripts train a small network that adds a
plausible texture back. The texture is made up (what the phone erased can't be
recovered), but it comes only from the picture, so it moves with the face rather than
crawling.

They need Python with PyTorch (CUDA), NumPy, OpenCV (5, for its YuNet face detector) and
FFmpeg (an LGPL build will do). Data goes in `$TEXTURE_TRAIN_DIR` (by default
`texture-train-data`).

1. Tears of Steel's lossless 1080p frames (CC BY 3.0, © Blender Foundation,
   mango.blender.org), from Xiph: about 38 GB, into `png/`.

       python fetch_frames.py

2. The shots with faces, from the 1080p film (`TOS_FILM`, or `src/tears_of_steel_1080p.mov`).
   Every fifth shot is kept for testing:

       python find_shots.py

3. YuNet's model (MIT, from opencv_zoo) into `models/`:
   `face_detection_yunet_2023mar.onnx`. Then make the phone versions and the skin masks:

       python degrade.py

4. Train, and apply to the test runs:

       python train_texture.py --name t16x --dirs --tex 0.04 --dilations 1,2,4,2,1
       python train_texture.py --name ta01 --dirs --tex 0.04 --dilations 1,2,4,2,1 --init t16x --adv 0.01 --lr 5e-4 --steps 15000
       python train_texture.py --name ta01 --apply

   The first is trained on texture strength (by direction, so it doesn't make hatching);
   the second goes on with a discriminator as well, used only in training.

5. Score, look and watch:

       python score.py phone dir:texture-train-data/out-ta01
       python look.py 9291 dir:texture-train-data/out-ta01
       python clip.py ta01 9291 7849 --methods dir:texture-train-data/out-ta01

`score.py`'s columns are described at its top. 1 is right for each, except PSNR.

6. Into the player: the weights as `crates/ss-cuda/kernels/skin_nn.h`, then the kernels'
   PTX rebuilt (`scripts/build-kernels.ps1`). `skin_check` (an example in `crates/ss-cuda`)
   runs them on one raw frame, to compare with the network here.

       python train_texture.py --name ta01 --header
