# A crop of a run's middle frame, enlarged 2x: clean | phone | each METHOD | the skin mask,
# to compare by eye. Written to ROOT/look-<first>.png.
#
#   python look.py FIRST [--set phone] [--size 320] [METHOD...]  (methods as for score.py)
import argparse, os, subprocess
import numpy as np
from score import ROOT, W, FFMPEG, method_y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("first", type=int)
    ap.add_argument("methods", nargs="*")
    ap.add_argument("--set", default="phone")
    ap.add_argument("--size", type=int, default=320)
    a = ap.parse_args()
    d = np.load(os.path.join(ROOT, a.set, f"{a.first:05d}.npz"))
    mask = np.unpackbits(d["mask"], axis=-1)[..., :W].astype(bool)
    i = len(mask) // 2
    ys, xs = np.nonzero(mask[i])
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (400, 960)
    s = a.size
    y0, x0 = max(0, min(cy - s // 2, 800 - s)), max(0, min(cx - s // 2, W - s))
    tiles = [d["clean"][i], d["phone"][i]] + [method_y(m, d, a.first, a.set)[i] for m in a.methods]
    tiles = [t[y0:y0 + s, x0:x0 + s] for t in tiles] + [mask[i][y0:y0 + s, x0:x0 + s].astype(np.uint8) * 255]
    img = np.concatenate([np.kron(t, np.ones((2, 2), np.uint8)) for t in tiles], 1)
    out = os.path.join(ROOT, f"look-{a.first:05d}.png")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s",
                    f"{img.shape[1]}x{img.shape[0]}", "-i", "-", out], input=img.tobytes(), check=True)
    print(out)


if __name__ == "__main__":
    main()
