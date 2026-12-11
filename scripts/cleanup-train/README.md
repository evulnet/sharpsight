# Video shown at its own size: compression clean-up and supersampling

Two tries at putting Sharpsight's own networks on video shown no bigger than it is (4K on
a 4K screen). See [docs/research.md](../../docs/research.md) for the scores: the clean-up
network gained 0.1 dB and wasn't shipped; supersampling is in the player as an option.

They use the deblur scripts' data and scoring (`../blur-train/`, in `$BLUR_TRAIN_DIR`,
with Tears of Steel's frames in `$TOS_PNG`), FFmpeg with NVENC, and PyTorch (CUDA).

    python compress.py                       # the compress set: H.264, HEVC or AV1 at low bitrates
    python ../blur-train/train_deblur.py --name c32i --set compress --causal --init n32s --lr 1e-4 --steps 40000
    python ../blur-train/train_deblur.py --name c32i --set compress --apply
    UPSCALE_SCRIPTS=../upscale-train python supersample.py --ckpt UPSCALE_OUT/u32s1a.pt
    python ../blur-train/score.py --set compress phone dir:$BLUR_TRAIN_DIR/out-c32i dir:$BLUR_TRAIN_DIR/out-ss-u32s1a
