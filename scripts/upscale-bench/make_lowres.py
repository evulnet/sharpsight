# Makes half-size versions of test runs of Tears of Steel's lossless frames, to see how
# close upscaling gets back to the originals: 1920x800 shrunk to 960x400 (as a camera or
# a streaming service would, with a filter that doesn't alias), in two kinds:
#
# - "clean": nearly lossless (HEVC at QP 12), so only the upscaler's guesswork is tested;
# - "stream": H.264 (NVENC) at about 0.12 bits a pixel (1.1 Mb/s here), as streamed video is.
#
#   python make_lowres.py --runs RUNS.json [--train]
#
# RUNS.json lists runs as [first frame (1-based, the PNG frames' names), frames, ..., test]
# (scripts/blur-train/find_motion.py's, say); the test runs are used. For each, writes
# ROOT/<kind>/<first>.mp4, and ROOT/orig/<first>.npy with the original luma (uint8
# [frames, 800, 1920], BT.709 limited range) to score against.
#
# With --train, the other runs instead, for training an upscaler (scripts/upscale-train):
# ROOT/train/<kind>/<first>.mp4 and ROOT/train/orig/<first>.npy, in more kinds (a middle
# bitrate, and HEVC at a low one), each shrunk with a filter picked at random (cameras and
# services shrink in different ways, and a network shouldn't learn only one).
import argparse, json, os, subprocess
import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("UPSCALE_BENCH_DIR", "upscale-bench-data")
PNG = os.environ.get("TOS_PNG", os.path.join(ROOT, "png"))
W, H, FPS = 1920, 800, 24
COLOUR = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
KINDS = {
    "clean": ["-c:v", "hevc_nvenc", "-preset", "p7", "-rc", "constqp", "-qp", "12"],
    "stream": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-b:v", "1.1M", "-maxrate", "1.6M",
               "-bufsize", "2.2M", "-g", "48", "-bf", "2"],
}
TRAIN_KINDS = {
    **KINDS,
    "mid": ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-b:v", "2.5M", "-maxrate", "3.5M",
            "-bufsize", "5M", "-g", "48", "-bf", "2"],
    "hevc": ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr", "-b:v", "0.7M", "-maxrate", "1M",
             "-bufsize", "1.4M", "-g", "48", "-bf", "2"],
}
FILTERS = ["lanczos", "bicubic", "spline", "area", "bilinear"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--train", action="store_true", help="the training runs, not the test ones")
    a = ap.parse_args()
    runs = json.load(open(a.runs))
    runs = [r for r in (runs["runs"] if isinstance(runs, dict) else runs) if bool(r[4]) != a.train]
    root = os.path.join(ROOT, "train") if a.train else ROOT
    kinds = TRAIN_KINDS if a.train else KINDS
    for k in [*kinds, "orig"]:
        os.makedirs(os.path.join(root, k), exist_ok=True)
    for first, n, *_ in runs:
        src = ["-framerate", str(FPS), "-start_number", str(first), "-i", os.path.join(PNG, "%05d.png"),
               "-frames:v", str(n)]
        rng = np.random.default_rng(first)
        for kind, enc in kinds.items():
            out = os.path.join(root, kind, f"{first:05d}.mp4")
            if not os.path.exists(out):
                flt = FILTERS[rng.integers(len(FILTERS))] if a.train else "lanczos"
                vf = f"scale={W // 2}:{H // 2}:flags={flt},scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
                subprocess.run([FFMPEG, "-v", "error", "-y", *src, "-vf", vf, *enc, *COLOUR, out], check=True)
        orig = os.path.join(root, "orig", f"{first:05d}.npy")
        if not os.path.exists(orig):
            raw = subprocess.run([FFMPEG, "-v", "error", *src, "-vf",
                                  "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,extractplanes=y",
                                  "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            np.save(orig, np.frombuffer(raw, np.uint8).reshape(-1, H, W))
        print(first, flush=True)
    json.dump(runs, open(os.path.join(root, "runs.json"), "w"))


if __name__ == "__main__":
    main()
