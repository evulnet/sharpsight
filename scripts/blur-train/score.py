# Scores pictures of the test runs against the clean frames: where the blur added was over
# 1.5 samples long ("moving": ROOT/<set>/*.npz's masks), and where nothing was added
# ("still"), and over the whole picture:
#
# - sharpness, per band (fine to coarse: about 1, 2 and 4 samples across), where it moves:
#   the detail's strength in that band, as a share of the clean picture's. 1 is right;
#   blurred video's is well under, and sharpening that only adds contrast can make it look
#   right without being right, which "match" sees:
# - match: how much of the clean picture's detail (fine and middle bands together) is
#   really there, where it moves (correlation, 1 at best).
# - PSNR (dB) where it moves, where it's still (which nothing should spoil), and overall.
#
#   python score.py METHOD [METHOD...] [--set blur] [--runs test]
#
# A METHOD is "phone" (the blurred version), "clean", "dir:PATH" (PATH/<first>.mp4 or .npy,
# made from <set>/<first>.mp4, the same size) or "ffmpeg:FILTERS" (on the blurred version).
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
W, H = 1920, 800
SIGMAS = (0.7, 1.4, 2.8, 5.6)


def bands(y):
    g = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in SIGMAS]
    return [g[k] - g[k + 1] for k in range(3)], y - g[3]


def decode_y(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-an", "-vf",
                          "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,extractplanes=y",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def method_y(method, d, first, run):
    if method in ("phone", "clean"):
        return d[method]
    if method.startswith("dir:"):
        base = os.path.join(method[4:], f"{first:05d}")
        return np.load(base + ".npy") if os.path.exists(base + ".npy") else decode_y(base + ".mp4")
    if method.startswith("ffmpeg:"):
        src = os.path.join(ROOT, run, f"{first:05d}.mp4")
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-an", "-vf",
                              f"{method[7:]},format=yuv420p,extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray",
                              "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    raise SystemExit(f"unknown method {method}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--set", default="blur")
    ap.add_argument("--runs", default="test", help="test, train or all")
    a = ap.parse_args()
    runs = json.load(open(os.path.join(ROOT, a.set, "runs.json")))["runs"]
    pick = {"test": lambda r: r[4], "train": lambda r: not r[4], "all": lambda r: True}[a.runs]
    runs = [r for r in runs if pick(r)]
    print(f"{len(runs)} runs ({a.runs}) of {a.set}")
    print(f"{'method':40} {'sharp fine':>10} {'mid':>6} {'coarse':>6} {'match':>6} {'PSNR moving':>11} "
          f"{'still':>6} {'all':>6}")
    for method in a.methods:
        E = np.zeros((3, 2))
        XC = np.zeros(3)  # detail: cross term, out and clean energy
        se = {"moving": [0.0, 0], "still": [0.0, 0]}
        mse_all = []
        by_kind = {}
        for first, n, *_ in runs:
            d = np.load(os.path.join(ROOT, a.set, f"{first:05d}.npz"))
            mask = np.unpackbits(d["mask"], axis=-1)[..., :W].astype(bool)
            # Still: no blur there (the blur set), or no motion (sets without a blur map).
            still = d["blur"] == 0 if "blur" in d.files else ~mask
            kind = str(d["kind"]) if "kind" in d.files else None
            out = method_y(method, d, first, a.set)
            for i in range(min(len(out), len(d["clean"]))):
                c, o, m = d["clean"][i].astype(np.float32), out[i].astype(np.float32), mask[i]
                (bc, dc), (bo, do) = bands(c), bands(o)
                if m.any():
                    for k in range(3):
                        E[k] += (bo[k][m] ** 2).sum(), (bc[k][m] ** 2).sum()
                    XC += (do[m] * dc[m]).sum(), (do[m] ** 2).sum(), (dc[m] ** 2).sum()
                e = (o - c) ** 2
                se["moving"][0] += e[m].sum()
                se["moving"][1] += m.sum()
                se["still"][0] += e[still[i]].sum()
                se["still"][1] += still[i].sum()
                mse_all.append(e.mean())
                if kind:
                    by_kind.setdefault(kind, []).append(e.mean())
        sharp = np.sqrt(E[:, 0] / E[:, 1])
        match = XC[0] / np.sqrt(XC[1] * XC[2])
        psnr = lambda mse: 10 * np.log10(255 ** 2 / max(mse, 1e-9))
        pm = psnr(se["moving"][0] / max(se["moving"][1], 1))
        ps = psnr(se["still"][0] / max(se["still"][1], 1))
        print(f"{method[:40]:40} {sharp[0]:10.3f} {sharp[1]:6.3f} {sharp[2]:6.3f} {match:6.3f} {pm:11.2f} "
              f"{ps:6.2f} {psnr(np.mean(mse_all)):6.2f}", flush=True)
        if by_kind:
            print(f"{'':40} PSNR by kind: " + ", ".join(f"{k} {psnr(np.mean(v)):.2f}" for k, v in sorted(by_kind.items())),
                  flush=True)


if __name__ == "__main__":
    main()
