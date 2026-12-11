# Makes compressed versions of the deblur scripts' runs of Tears of Steel's lossless frames:
# what a stream or a small file does to video (blocking, ringing, smeared texture, steps in
# gradients). The same format as ../blur-train/blur.py's, so ../blur-train/train_deblur.py
# and score.py take it as they are (--set compress).
#
#   python compress.py [--set compress] [--runs all]
#
# Each run gets one codec (H.264, HEVC or AV1, on the GPU's encoder) at a bitrate drawn
# log-uniformly from 0.03 to 0.2 bits a pixel (a 5 Mb/s 1080p stream is about 0.1; 4K
# streams 0.07 to 0.12). A tenth of the runs ("none") are encoded at 0.8 bits a pixel,
# nearly clean, so the network learns to leave good video alone.
#
# For each run in ROOT/runs.json: ROOT/<set>/<first>.mp4, and <first>.npz with "clean" and
# "phone" (the compressed version's) luma (uint8 [frames, H, W], BT.709 limited range),
# "mask": where the picture moves (packed bits), and the run's settings.
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
PNG = os.environ.get("TOS_PNG", os.path.join(ROOT, "png"))
W, H, FPS = 1920, 800, 24
YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
ENCODERS = {"h264": "h264_nvenc", "hevc": "hevc_nvenc", "av1": "av1_nvenc"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="compress")
    ap.add_argument("--runs", default="all", help="test, train or all")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.set)
    os.makedirs(out, exist_ok=True)
    runs = json.load(open(os.path.join(ROOT, "runs.json")))
    pick = {"test": lambda r: r[4], "train": lambda r: not r[4], "all": lambda r: True}[a.runs]
    for first, n, *_ in filter(pick, runs):
        path = os.path.join(out, f"{first:05d}")
        if os.path.exists(path + ".npz"):
            continue
        rng = np.random.default_rng(first + 11)
        codec = ["h264", "hevc", "av1"][rng.integers(3)]
        clean_run = rng.random() < 0.1
        kind = "none" if clean_run else codec
        bpp = 0.8 if clean_run else float(np.exp(rng.uniform(np.log(0.03), np.log(0.2))))
        mbps = bpp * W * H * FPS / 1e6
        subprocess.run([FFMPEG, "-v", "error", "-y", "-framerate", str(FPS), "-start_number", str(first), "-i",
                        os.path.join(PNG, "%05d.png"), "-frames:v", str(n), "-vf", YUV, "-c:v", ENCODERS[codec],
                        "-preset", "p5", "-rc", "vbr", "-b:v", f"{mbps:.2f}M", "-maxrate", f"{mbps * 1.5:.2f}M",
                        "-bufsize", f"{mbps * 2:.2f}M", "-g", "48", "-color_primaries", "bt709", "-color_trc",
                        "bt709", "-colorspace", "bt709", path + ".mp4"], check=True)

        def luma(src):
            raw = subprocess.run([FFMPEG, "-v", "error", *src, "-an", "-vf", f"{YUV},extractplanes=y", "-f", "rawvideo",
                                  "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(-1, H, W)

        clean = luma(["-framerate", str(FPS), "-start_number", str(first), "-i", os.path.join(PNG, "%05d.png"),
                      "-frames:v", str(n)])
        coded = luma(["-i", path + ".mp4"])
        # Where it moves: the clean frames' change from the one before, smoothed.
        c = clean.astype(np.float32)
        diff = np.abs(np.diff(c, axis=0, prepend=c[:1]))
        mask = np.stack([cv2.GaussianBlur(d, (0, 0), 3) > 4 for d in diff])
        err = float(np.sqrt(np.mean((coded.astype(np.float32) - c) ** 2)))
        np.savez_compressed(path + ".npz", clean=clean, phone=coded, mask=np.packbits(mask, axis=-1), first=first, kind=kind,
                            codec=codec, bpp=bpp, mbps=mbps, error=err)
        print(f"{first}: {kind}, {bpp:.3f} bits a pixel ({mbps:.1f} Mb/s), error {err:.2f} codes, "
              f"moving {mask.mean() * 100:.0f}%", flush=True)
    json.dump({"set": a.set, "runs": runs}, open(os.path.join(out, "runs.json"), "w"))


if __name__ == "__main__":
    main()
