# Finds the shots of Tears of Steel with the most skin in them, for the texture network's
# training and scoring: samples the film every few frames (small), marks skin-coloured
# samples (a YCbCr rule), splits at cuts, and lists the runs of frames with the most skin,
# with a contact sheet to check them by eye.
#
#   python find_shots.py [--every 6] [--top 60] [--run 48]
#
# Writes ROOT/shots.json (runs as [first frame, frames, skin, shot, test], the first frame
# 1-based like the PNG frames' names; every fifth shot's runs are for testing, never
# training, so no shot is in both) and ROOT/shots.png.
import argparse, json, os, subprocess
import numpy as np

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("TEXTURE_TRAIN_DIR", "texture-train-data")
FILM = os.environ.get("TOS_FILM", os.path.join(ROOT, "src", "tears_of_steel_1080p.mov"))
W, H = 384, 160


def skin(rgb):
    # Chai and Ngan's rule in YCbCr, with very dark and very bright left out.
    f = rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (cb >= 77) & (cb <= 127) & (cr >= 137) & (cr <= 173) & (y > 50) & (y < 235)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=6)
    ap.add_argument("--top", type=int, default=240)
    ap.add_argument("--run", type=int, default=32)
    a = ap.parse_args()
    vf = f"select='not(mod(n,{a.every}))',scale={W}:{H}"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", FILM, "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    n = len(fr)
    frac = np.array([skin(f).mean() for f in fr])
    # Cuts: a big change from one sample to the next, against the changes around it (so a
    # moving camera isn't a cut).
    small = fr[:, ::8, ::8].astype(np.float32).mean(-1)
    diff = np.r_[np.inf, np.abs(np.diff(small, axis=0)).mean((1, 2))]
    near = np.array([np.median(np.r_[diff[max(1, i - 5):i], diff[i + 1:i + 6]]) if i else 0 for i in range(n)])
    cut = (diff > 14) & (diff > 3 * near)
    # Shots as sample ranges; each scored by its skin, and split into runs of a.run frames.
    starts = list(np.flatnonzero(cut)) + [n]
    runs = []
    for s, e in zip(starts[:-1], starts[1:]):
        first, last = s * a.every, e * a.every  # frames [first, last) (0-based)
        for f0 in range(first + 2, last - a.run - 2, a.run):  # clear of the cut
            idx = range(f0 // a.every, min((f0 + a.run) // a.every + 1, e))
            runs.append((float(np.mean(frac[list(idx)])), f0 + 1, a.run))
    runs.sort(reverse=True)
    # At most three runs from one shot, so the set isn't one face.
    picked, per_shot = [], {}
    for sc, f0, ln in runs:
        shot = int(np.searchsorted(np.array(starts) * a.every, f0 - 1, side="right"))
        if sc < 0.03 or per_shot.get(shot, 0) >= 3:
            continue
        per_shot[shot] = per_shot.get(shot, 0) + 1
        picked.append([f0, ln, round(sc, 3), shot, shot % 5 == 0])
        if len(picked) == a.top:
            break
    picked.sort()
    json.dump(picked, open(os.path.join(ROOT, "shots.json"), "w"), indent=0)
    print(f"{n} samples, {len(starts) - 1} shots, {len(picked)} runs picked "
          f"({sum(p[1] for p in picked)} frames)")
    # Contact sheet: each run's middle sample, skin tinted green on the right half.
    cols, tw, th = 12, W // 4, H // 4
    rows = (len(picked) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, (f0, ln, sc, *_) in enumerate(picked):
        img = fr[min((f0 - 1 + ln // 2) // a.every, n - 1)][::4, ::4].copy()
        m = skin(img)
        half = np.zeros_like(m)
        half[:, tw // 2:] = True
        img[m & half] = (img[m & half] * 0.5 + np.array([0, 127, 0])).astype(np.uint8)
        r, c = divmod(i, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = img
    p = subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                        f"{sheet.shape[1]}x{sheet.shape[0]}", "-i", "-", os.path.join(ROOT, "shots.png")],
                       input=sheet.tobytes())
    if p.returncode:
        raise SystemExit("couldn't write the contact sheet")


if __name__ == "__main__":
    main()
