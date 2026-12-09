# Finds runs of Tears of Steel with motion in them, for the motion blur network's training
# and scoring: samples the film (small, every other frame), measures motion between samples
# (DIS optical flow), splits at cuts, and lists runs of frames: mostly the ones that move
# most, some that barely move (so the network learns to leave still pictures alone).
#
#   python find_motion.py [--run 32] [--top 160] [--still 0.2]
#
# Writes ROOT/runs.json: [first frame (1-based, like the PNG frames' names), frames, motion
# (median pixels a frame, at full size), shot, test]. Every fifth shot's runs are for
# testing, never training.
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
FILM = os.environ.get("TOS_FILM", os.path.join(ROOT, "src", "tears_of_steel_1080p.mov"))
W, H, EVERY = 480, 200, 2  # a quarter of 1920x800


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=int, default=32)
    ap.add_argument("--top", type=int, default=160)
    ap.add_argument("--still", type=float, default=0.2, help="share of the runs that barely move")
    a = ap.parse_args()
    # The film's picture is 1920x800 inside 1920x1080 (black bars), as the PNG frames are.
    vf = f"select='not(mod(n,{EVERY}))',crop=1920:800,scale={W}:{H},format=gray"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", FILM, "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    n = len(fr)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    motion = np.zeros(n)
    diff = np.full(n, np.inf)
    for i in range(1, n):
        f = dis.calc(fr[i - 1], fr[i], None)
        # Pixels a frame at full size: four times the small picture's, over EVERY frames.
        motion[i] = np.median(np.hypot(f[..., 0], f[..., 1])) * 4 / EVERY
        diff[i] = np.abs(fr[i].astype(np.float32) - fr[i - 1]).mean()
    near = np.array([np.median(np.r_[diff[max(1, i - 5):i], diff[i + 1:i + 6]]) if i else 0 for i in range(n)])
    cut = (diff > 14) & (diff > 3 * near)
    cut[0] = True
    starts = list(np.flatnonzero(cut)) + [n]
    runs = []
    for shot, (s, e) in enumerate(zip(starts[:-1], starts[1:])):
        first, last = s * EVERY, e * EVERY
        for f0 in range(first + 3, last - a.run - 3, a.run):  # clear of the cuts
            idx = list(range(f0 // EVERY + 1, min((f0 + a.run) // EVERY + 1, e)))
            # Not across a cut find_shots missed.
            if len(idx) and not cut[idx].any():
                runs.append((float(np.median(motion[idx])), f0 + 1, shot))
    moving = sorted([r for r in runs if r[0] >= 2.0], reverse=True)
    still = [r for r in runs if r[0] < 0.7]
    rng = np.random.default_rng(0)
    rng.shuffle(still)
    picked, per_shot = [], {}
    want = {"moving": int(a.top * (1 - a.still)), "still": a.top - int(a.top * (1 - a.still))}
    for kind, pool in (("moving", moving), ("still", still)):
        got = 0
        for m, f0, shot in pool:
            if per_shot.get(shot, 0) >= 3 or got == want[kind]:
                continue
            per_shot[shot] = per_shot.get(shot, 0) + 1
            picked.append([f0, a.run, round(m, 2), shot, shot % 5 == 0])
            got += 1
    picked.sort()
    os.makedirs(ROOT, exist_ok=True)
    json.dump(picked, open(os.path.join(ROOT, "runs.json"), "w"), indent=0)
    test = [p for p in picked if p[4]]
    print(f"{n} samples, {len(starts) - 1} shots, {len(picked)} runs ({len(test)} test, from "
          f"{len({p[3] for p in test})} shots); motion median {np.median([p[2] for p in picked]):.1f} px a frame")


if __name__ == "__main__":
    main()
