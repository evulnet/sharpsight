# Scores upscaled test runs (1920x800) against the originals, over the whole picture:
#
# - sharpness, per band (fine to coarse: about 1, 2 and 4 samples across): the detail's
#   strength in that band, as a share of the original's. 1 is right; under is soft, over
#   is over-sharpened (or made-up detail).
# - match: how much of the original's detail (fine and middle bands together) is really
#   there (correlation, 1 at best): real detail, not only as strong.
# - flicker: how much the fine detail changes frame to frame, against how much the
#   original's does, for the strength it has. 1 is right; over it, detail shimmers.
# - steadiness: how much each frame's fine detail (as a share of the original's) varies
#   over a run, as the spread (standard deviation) of that share across frames, in
#   per cent of its mean. 0 is steady; detail that comes and goes from frame to frame
#   scores high, even where the average looks right. Only frames whose original has
#   detail to measure (fine band over 0.5 of a code value, RMS) count: a fade through
#   black would otherwise swamp it.
# - PSNR (dB).
#
#   python score.py KIND METHOD [METHOD...] [--every K]
#
# KIND is the low-res set ("clean" or "stream"). A METHOD is "dir:PATH" (PATH/<first>.mp4 or
# .npy, 1920x800) or "ffmpeg:FILTERS" (FFmpeg's filters on ROOT/<KIND>/<first>.mp4, which
# must make it 1920x800).
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("UPSCALE_BENCH_DIR", "upscale-bench-data")
W, H = 1920, 800
SIGMAS = (0.7, 1.4, 2.8, 5.6)
TV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,extractplanes=y"


def bands(y):
    g = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in SIGMAS]
    return [g[k] - g[k + 1] for k in range(3)], y - g[3]


def frames(args):
    raw = subprocess.run([FFMPEG, "-v", "error", *args, "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def method_y(method, kind, first):
    if method.startswith("dir:"):
        base = os.path.join(method[4:], f"{first:05d}")
        return np.load(base + ".npy") if os.path.exists(base + ".npy") else frames(["-i", base + ".mp4", "-vf", TV])
    if method.startswith("ffmpeg:"):
        return frames(["-i", os.path.join(ROOT, kind, f"{first:05d}.mp4"), "-vf", f"{method[7:]},{TV}"])
    raise SystemExit(f"unknown method {method}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--every", type=int, default=1, help="only every K-th run (as the bitrate ladder uses)")
    a = ap.parse_args()
    runs = json.load(open(os.path.join(ROOT, "runs.json")))[::a.every]
    print(f"{len(runs)} runs, from {a.kind}")
    print(f"{'method':44} {'sharp fine':>10} {'mid':>6} {'coarse':>6} {'match':>6} {'flicker':>7} {'steady':>6} "
          f"{'PSNR':>6}")
    for method in a.methods:
        E, XC, TF, mse, spread = np.zeros((3, 2)), np.zeros(3), np.zeros(2), [], []
        for first, n, *_ in runs:
            orig = np.load(os.path.join(ROOT, "orig", f"{first:05d}.npy"))
            out = method_y(method, a.kind, first)
            prev, share = None, []
            for i in range(min(len(orig), len(out))):
                c, o = orig[i].astype(np.float32), out[i].astype(np.float32)
                (bc, dc), (bo, do) = bands(c), bands(o)
                for k in range(3):
                    E[k] += (bo[k] ** 2).sum(), (bc[k] ** 2).sum()
                XC += (do * dc).sum(), (do ** 2).sum(), (dc ** 2).sum()
                if prev is not None and np.abs(c - prev[2]).mean() < 12:
                    TF += ((bo[0] - prev[1]) ** 2).sum(), ((bc[0] - prev[0]) ** 2).sum()
                prev = (bc[0], bo[0], c)
                mse.append(((o - c) ** 2).mean())
                if np.sqrt((bc[0] ** 2).mean()) > 0.5:
                    share.append(np.sqrt((bo[0] ** 2).sum() / (bc[0] ** 2).sum()))
            if len(share) >= 8:
                share = np.array(share)
                spread.append(share.std() / share.mean() * 100)
        sharp = np.sqrt(E[:, 0] / E[:, 1])
        match = XC[0] / np.sqrt(XC[1] * XC[2])
        flick = np.sqrt(TF[0] / TF[1]) / sharp[0] if TF[1] > 0 else float("nan")
        psnr = 10 * np.log10(255 ** 2 / np.mean(mse))
        print(f"{method[-44:]:44} {sharp[0]:10.3f} {sharp[1]:6.3f} {sharp[2]:6.3f} {match:6.3f} {flick:7.3f} "
              f"{np.mean(spread):6.2f} {psnr:6.2f}", flush=True)


if __name__ == "__main__":
    main()
