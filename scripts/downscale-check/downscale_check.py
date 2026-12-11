# Shrinking a picture for a smaller window: in the video's own (gamma) values, as the
# player did, against in linear light (what a screen's light is: the physically right
# average), and against linear luma only (which works on YUV before colour conversion,
# where the player can shrink first). All with the player's kernel (Catmull-Rom widened by
# the shrink), scored against the linear-light area average (what a camera with that many
# pixels would see) in PSNR of the gamma values, and the brightness of thin detail.
#
# On the CPU: Tears of Steel's test frames ($TOS_PNG, runs from $BLUR_TRAIN_DIR/runs.json)
# and made test pictures (thin lines, stars, white text on dark, a zone plate, fine
# coloured stripes).
#
#   python downscale_check.py
import json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
PNG = os.environ.get("TOS_PNG", "png")
RUNS = os.path.join(os.environ.get("BLUR_TRAIN_DIR", "."), "runs.json")
K = np.array([0.2126, 0.7152, 0.0722])
G = 2.4  # BT.1886's


def lin(x):
    return np.clip(x, 0, 1) ** G


def enc(x):
    return np.clip(x, 0, 1) ** (1 / G)


def cr(x):
    a = np.abs(x)
    return np.where(a < 1, (1.5 * a - 2.5) * a * a + 1, np.where(a < 2, ((-0.5 * a + 2.5) * a - 4) * a + 2, 0))


def mitchell(x):
    a = np.abs(x)
    B = C = 1 / 3
    return np.where(a < 1, ((12 - 9 * B - 6 * C) * a ** 3 + (-18 + 12 * B + 6 * C) * a ** 2 + 6 - 2 * B) / 6,
                    np.where(a < 2, ((-B - 6 * C) * a ** 3 + (6 * B + 30 * C) * a ** 2 + (-12 * B - 48 * C) * a
                                     + 8 * B + 24 * C) / 6, 0))


KERNEL = [cr]


def matrix(n_in, n_out):
    # The player's shrink as a matrix: output i at input (i + 0.5) * r - 0.5, Catmull-Rom
    # widened r times, weights normalised, edges clamped.
    r = n_in / n_out
    M = np.zeros((n_out, n_in))
    for i in range(n_out):
        p = (i + 0.5) * r - 0.5
        js = np.arange(int(np.floor(p - 2 * r)), int(np.ceil(p + 2 * r)) + 1)
        w = KERNEL[0]((js - p) / r)
        np.add.at(M[i], np.clip(js, 0, n_in - 1), w)
        M[i] /= M[i].sum()
    return M


def shrink(img, f):
    h, w = img.shape[:2]
    My, Mx = matrix(h, h // f), matrix(w, w // f)
    rows = np.tensordot(My, img, axes=(1, 0))  # [h/f, w, c]
    return np.tensordot(rows, Mx, axes=(1, 1)).transpose(0, 2, 1)


def area(img, f):
    h, w = img.shape[:2]
    h, w = h // f * f, w // f * f
    return img[:h, :w].reshape(h // f, f, w // f, f, -1).mean((1, 3))


def to_ycc(x):
    y = x @ K
    return np.stack([y, (x[..., 2] - y) / 1.8556, (x[..., 0] - y) / 1.5748], -1)


def from_ycc(c):
    y, cb, cr_ = c[..., 0], c[..., 1], c[..., 2]
    r, b = y + 1.5748 * cr_, y + 1.8556 * cb
    g = (y - K[0] * r - K[2] * b) / K[1]
    return np.stack([r, g, b], -1)


def methods(img, f):
    out = {}
    out["gamma (as now)"] = shrink(img, f)
    out["linear RGB"] = enc(shrink(lin(img), f))
    # Linear luma only: Y' linearised, chroma as it is (what works on YUV planes).
    c = to_ycc(img)
    c2 = shrink(c, f)
    c2[..., 0] = enc(shrink(lin(c[..., :1]), f)[..., 0])
    out["linear luma"] = from_ycc(c2)
    # Linear luma, kept within the nearest f x f samples' range (no ringing past them).
    yl = lin(c[..., 0])
    h, w = yl.shape
    hh, ww = h // f * f, w // f * f
    blk = yl[:hh, :ww].reshape(hh // f, f, ww // f, f)
    lo, hi = blk.min((1, 3)), blk.max((1, 3))
    c3 = c2.copy()
    y3 = shrink(yl[..., None], f)[: hh // f, : ww // f, 0]
    c3 = c3[: hh // f, : ww // f]
    c3[..., 0] = enc(np.clip(y3, lo, hi))
    out["linear luma, clamped"] = from_ycc(c3)
    # Linear RGB, each colour kept within the nearest f x f samples' range (what the
    # display's shader can do, on RGB).
    lrgb = lin(img)
    blkl = lrgb[:hh, :ww].reshape(hh // f, f, ww // f, f, 3)
    out["linear RGB, clamped"] = enc(np.clip(shrink(lrgb, f)[: hh // f, : ww // f], blkl.min((1, 3)), blkl.max((1, 3))))
    # The same clamp on the gamma shrink, to tell the clamp's part from linear light's.
    blk3 = img[:hh, :ww].reshape(hh // f, f, ww // f, f, 3)
    out["gamma, clamped"] = np.clip(out["gamma (as now)"][: hh // f, : ww // f], blk3.min((1, 3)), blk3.max((1, 3)))
    KERNEL[0] = mitchell
    c4 = shrink(c, f)
    c4[..., 0] = enc(shrink(lin(c[..., :1]), f)[..., 0])
    out["linear luma, Mitchell"] = from_ycc(c4)
    KERNEL[0] = cr
    return out


def psnr(a, b):
    return 10 * np.log10(1 / np.mean((np.clip(a, 0, 1) - b) ** 2))


def made():
    h, w = 960, 1920
    pics = {}
    a = np.full((h, w, 3), 0.05)
    for x in range(40, w, 37):
        a[:, x] = 1.0
    for y in range(30, h, 41):
        a[y, :] = 0.9
    pics["thin lines"] = a
    rng = np.random.default_rng(1)
    s = np.full((h, w, 3), 0.02)
    ys, xs = rng.integers(0, h, 3000), rng.integers(0, w, 3000)
    s[ys, xs] = rng.uniform(0.5, 1.0, (3000, 1))
    pics["stars"] = s
    t = np.zeros((h, w, 3), np.uint8)
    for i in range(12):
        cv2.putText(t, "Subtitles and credits, small white text 0123456789", (20, 70 + i * 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0 + 0.1 * (i % 4), (255, 255, 255), 1 + i % 2, cv2.LINE_AA)
    pics["white text on dark"] = t / 255.0
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (w * 0.9)
    z = 0.5 + 0.5 * np.cos(np.pi * r2)
    pics["zone plate"] = np.repeat(z[..., None], 3, -1)
    c = np.zeros((h, w, 3))
    c[:, 0::2, 0] = 1.0
    c[:, 1::2, 1] = 1.0
    c[: h // 2, :, 2] = 0.0
    pics["red/green stripes"] = c
    return pics


def tos():
    runs = [r for r in json.load(open(RUNS)) if r[4]][::4][:8]
    for first, n, *_ in runs:
        raw = subprocess.run([FFMPEG, "-v", "error", "-i", os.path.join(PNG, f"{first + n // 2:05d}.png"), "-f",
                              "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        yield f"run {first}", np.frombuffer(raw, np.uint8).reshape(800, 1920, 3) / 255.0


def main():
    names = ["gamma (as now)", "linear RGB", "linear luma", "linear luma, clamped", "gamma, clamped", "linear RGB, clamped"]
    for f in (2, 3):
        print(f"--- shrunk {f}x: PSNR against the linear-light area average; then mean brightness, % of the reference's")
        tot = {m: [] for m in names}
        for name, img in [*made().items(), *tos()]:
            ref = enc(area(lin(img), f))
            res = methods(img, f)
            h, w = ref.shape[:2]
            row = []
            for m in names:
                o = res[m][:h, :w]
                p = psnr(o, ref)
                bright = 100 * np.mean(lin(o)) / max(np.mean(lin(ref)), 1e-9)
                row.append(f"{p:6.2f} {bright:5.1f}%")
                if name.startswith("run"):
                    tot[m].append(p)
            print(f"{name:20s} " + "  ".join(row), flush=True)
        print(f"{'Tears of Steel mean':20s} " + "  ".join(f"{np.mean(tot[m]):6.2f}       " for m in names))
    print("columns: " + ", ".join(names))


if __name__ == "__main__":
    main()
