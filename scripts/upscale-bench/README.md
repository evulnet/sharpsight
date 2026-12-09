# Upscaling benchmark (research)

How close upscalers get back to the original. Tears of Steel's lossless 1080p frames
(CC BY 3.0, © Blender Foundation, mango.blender.org) are shrunk to half size, upscaled
back, and compared with the originals. The comparison covers sharpness per band, how much
of the real detail is there, flicker, how steady the detail is from frame to frame, and
PSNR. See [docs/research.md](../../docs/research.md) for the results.

It needs Python with NumPy and OpenCV, and FFmpeg with NVENC. The runs are the test runs
of `../blur-train/find_motion.py` (none of them was trained on).

    python make_lowres.py --runs blur-train-data/runs.json
    python score.py clean ffmpeg:scale=1920:800:flags=lanczos dir:PATH ...
    python score.py stream ...

`make_lowres.py` makes two half-size versions: `clean` (nearly lossless) and `stream`
(H.264 at about 1.1 Mb/s). Anything to test upscales `$UPSCALE_BENCH_DIR/<kind>/<first>.mp4`
to 1920x800 into a folder of its own, as `<first>.mp4` or `.npy`. Sharpsight's exports
did this with `sharpsight export IN OUT --size double` and each VSR setting.
