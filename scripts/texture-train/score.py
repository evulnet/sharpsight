# Scores pictures of the test runs against the clean frames, on skin (ROOT/<set>/*.npz's
# masks) and over the whole picture:
#
# - texture, per band (fine to coarse: about 1, 2 and 4 samples across): the strength of the
#   detail in that band, as a share of the clean picture's. 1 is right; phone video's skin is
#   well under. Added texture that's wrong still counts here; "match" doesn't: it's how much
#   of the clean fine detail is really there (correlation, fine band), 1 at best.
# - flicker: how much the fine detail changes from frame to frame, against how much the
#   clean frames' does, for the strength it has (so smoother isn't steadier by default).
#   1 is right; over it, texture shimmers or crawls.
# - hatch: how much of the fine detail's change runs across and down, against along the
#   diagonals, as a share of the clean picture's. 1 is right; over it the detail's lined up
#   on the grid (an encoder's blocks, made stronger), where skin's has no direction.
# - PSNR (dB) on skin and over the whole picture, so nothing's damaged on the way.
#
#   python score.py METHOD [METHOD...] [--set phone] [--runs test]
#
# A METHOD is "phone" (the phone version itself), "clean", "dir:PATH" (PATH/<first>.mp4 or
# .npy, as made by something else from <set>/<first>.mp4, the same size), or
# "ffmpeg:FILTERS" (FFmpeg's filters on the phone version).
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("TEXTURE_TRAIN_DIR", "texture-train-data")
W, H = 1920, 800
SIGMAS = (0.7, 1.4, 2.8, 5.6)


def bands(y):
    g = [y] + [cv2.GaussianBlur(y, (0, 0), s) for s in SIGMAS]
    return [g[k] - g[k + 1] for k in range(3)]


def decode_y(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-an", "-vf",
                          "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,extractplanes=y",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def method_y(method, d, first, run):
    if method == "phone":
        return d["phone"]
    if method == "clean":
        return d["clean"]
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


def score_run(clean, out, mask):
    n = min(len(clean), len(out))
    e = np.zeros((3, 2))  # band energies, out and clean
    xc = np.zeros(2)  # fine band: cross term, out energy
    tf = np.zeros(2)  # fine band's change frame to frame, out and clean
    hv = np.zeros((2, 2))  # fine band: across and down, diagonals; out and clean
    se_skin = se_all = px_skin = 0.0
    prev = None
    for i in range(n):
        c, o = clean[i].astype(np.float32), out[i].astype(np.float32)
        m = mask[i]
        bc, bo = bands(c), bands(o)
        if m.any():
            for k in range(3):
                e[k] += (bo[k][m] ** 2).sum(), (bc[k][m] ** 2).sum()
            xc += (bo[0][m] * bc[0][m]).sum(), 0
            for j, b in enumerate((bo[0], bc[0])):
                dx, dy = np.diff(b, axis=1)[:-1], np.diff(b, axis=0)[:, :-1]
                d1, d2 = b[1:, 1:] - b[:-1, :-1], b[1:, :-1] - b[:-1, 1:]
                mm = m[:-1, :-1]
                hv[0, j] += (dx[mm] ** 2).sum() + (dy[mm] ** 2).sum()
                hv[1, j] += (d1[mm] ** 2).sum() + (d2[mm] ** 2).sum()
            # (Not across a cut: the shots' runs can have one find_shots.py missed.)
            if prev is not None and np.abs(c - prev[3]).mean() < 12:
                mm = m & prev[2]
                tf += ((bo[0] - prev[1])[mm] ** 2).sum(), ((bc[0] - prev[0])[mm] ** 2).sum()
        d = (o - c) ** 2
        se_all += d.mean()
        se_skin += d[m].sum()
        px_skin += m.sum()
        prev = (bc[0], bo[0], m, c)
    return e, xc, tf, hv, se_skin, px_skin, se_all / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--set", default="phone")
    ap.add_argument("--runs", default="test", help="test, train or all")
    a = ap.parse_args()
    runs = json.load(open(os.path.join(ROOT, a.set, "runs.json")))["runs"]
    # The runs find_shots.py marked for testing (whole shots, never trained on), or not.
    pick = {"test": lambda r: r[4], "train": lambda r: not r[4], "all": lambda r: True}[a.runs]
    runs = [r for r in runs if pick(r)]
    print(f"{len(runs)} runs ({a.runs}) of {a.set}")
    print(f"{'method':40} {'tex fine':>8} {'mid':>6} {'coarse':>6} {'match':>6} {'flicker':>7} "
          f"{'hatch':>6} {'PSNR skin':>9} {'all':>6}")
    for method in a.methods:
        E, XC, TF, HV, SE, PX, MSE = np.zeros((3, 2)), np.zeros(2), np.zeros(2), np.zeros((2, 2)), 0.0, 0.0, []
        for first, n, *_ in runs:
            d = np.load(os.path.join(ROOT, a.set, f"{first:05d}.npz"))
            mask = np.unpackbits(d["mask"], axis=-1)[..., :W].astype(bool)
            e, xc, tf, hv, se, px, mse = score_run(d["clean"], method_y(method, d, first, a.set), mask)
            E += e
            XC += xc
            TF += tf
            HV += hv
            SE += se
            PX += px
            MSE.append(mse)
        tex = np.sqrt(E[:, 0] / E[:, 1])
        match = XC[0] / np.sqrt(E[0, 0] * E[0, 1])
        flick = np.sqrt(TF[0] / TF[1]) / tex[0]
        hatch = (HV[0, 0] / HV[1, 0]) / (HV[0, 1] / HV[1, 1])
        psnr = lambda mse: 10 * np.log10(255 ** 2 / mse)
        print(f"{method[:40]:40} {tex[0]:8.3f} {tex[1]:6.3f} {tex[2]:6.3f} {match:6.3f} {flick:7.3f} {hatch:6.3f} "
              f"{psnr(SE / PX):9.2f} {psnr(np.mean(MSE)):6.2f}", flush=True)


if __name__ == "__main__":
    main()
