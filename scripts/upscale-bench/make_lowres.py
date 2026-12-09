# Makes half-size versions of test runs of Tears of Steel's lossless frames, to see how
# close upscaling gets back to the originals: 1920x800 shrunk to 960x400 (as a camera or
# a streaming service would, with a filter that doesn't alias), in two kinds:
#
# - "clean": nearly lossless (HEVC at QP 12), so only the upscaler's guesswork is tested;
# - "stream": H.264 (NVENC) at about 0.12 bits a pixel (1.1 Mb/s here), as streamed video is.
#
#   python make_lowres.py --runs RUNS.json
#
# RUNS.json lists runs as [first frame (1-based, the PNG frames' names), frames, ..., test]
# (scripts/blur-train/find_motion.py's, say); the test runs are used. For each, writes
# ROOT/<kind>/<first>.mp4, and ROOT/orig/<first>.npy with the original luma (uint8
# [frames, 800, 1920], BT.709 limited range) to score against.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    runs = json.load(open(a.runs))
    runs = [r for r in (runs["runs"] if isinstance(runs, dict) else runs) if r[4]]
    for k in [*KINDS, "orig"]:
        os.makedirs(os.path.join(ROOT, k), exist_ok=True)
    for first, n, *_ in runs:
        src = ["-framerate", str(FPS), "-start_number", str(first), "-i", os.path.join(PNG, "%05d.png"),
               "-frames:v", str(n)]
        for kind, enc in KINDS.items():
            out = os.path.join(ROOT, kind, f"{first:05d}.mp4")
            if not os.path.exists(out):
                vf = f"scale={W // 2}:{H // 2}:flags=lanczos,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
                subprocess.run([FFMPEG, "-v", "error", "-y", *src, "-vf", vf, *enc, *COLOUR, out], check=True)
        orig = os.path.join(ROOT, "orig", f"{first:05d}.npy")
        if not os.path.exists(orig):
            raw = subprocess.run([FFMPEG, "-v", "error", *src, "-vf",
                                  "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,extractplanes=y",
                                  "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            np.save(orig, np.frombuffer(raw, np.uint8).reshape(-1, H, W))
        print(first, flush=True)
    json.dump(runs, open(os.path.join(ROOT, "runs.json"), "w"))


if __name__ == "__main__":
    main()
