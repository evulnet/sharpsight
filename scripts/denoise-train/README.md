# Denoising: training data and recipe

The denoiser is the deblur's network shape trained on noise, so it uses
`../blur-train/` for everything but the data. `$BLUR_TRAIN_DIR` and `$TOS_PNG` as
there (Tears of Steel's lossless frames, CC-BY, and the deblur's `runs.json`).

```
python noise.py                                    # the noise set: $BLUR_TRAIN_DIR/noise
python ../blur-train/train_deblur.py --name n32s --set noise --kinds sensor,none --causal --leaky 0.1 --steps 40000
python ../blur-train/train_deblur.py --name n32s --set noise --apply
python ../blur-train/score.py --set noise phone dir:$BLUR_TRAIN_DIR/out-n32s ffmpeg:nlmeans=s=2.5
python ../blur-train/train_deblur.py --name n32s --header   # then out/n32s.h becomes
                                                            # crates/ss-cuda/kernels/denoise_nn.h
```

`../build-kernels.ps1` builds `denoise.ptx` from `deblur.cu` with `-DDENOISE`.

Two things matter, found the hard way (docs/research.md has the numbers):

- **`--kinds sensor,none`**: trained on the whole set, film grain included, the network
  never starts. Blurring helps the sensor noise and hurts the grain and clean runs, so
  early on there's nothing to follow.
- **`--leaky 0.1`**: without it, the units of the last hidden layer switch off in the
  first hundred steps and few come back. The slope eases to a plain ReLU by halfway, so
  the kernel needn't change.
