# Makes motion-blurred versions of runs of Tears of Steel's lossless frames: what a long
# shutter (a phone's, in low light, or a camera set slow) does to motion. Each frame is
# averaged, in linear light, along the path each pixel moves over the extra exposure (from
# DIS optical flow to the frames either side), plus, for some runs, a camera shake of the
# whole picture. Then it's encoded as HEVC, at a phone's bitrate.
#
#   python blur.py [--set blur] [--runs all]
#
# The film itself was shot with a shutter open half of each frame, so the frames already
# carry that much blur: what's added is a longer shutter's on top (from a third to a whole
# frame more), which is what a network can learn to take back off.
#
# For each run in ROOT/runs.json: ROOT/<set>/<first>.mp4, and <first>.npz with the clean
# and blurred luma (uint8 [frames, H, W], BT.709 limited range, "clean" and "phone" as for
# the texture scripts), and "mask": where the blur added is over 1.5 samples long (packed
# bits); "blur": its length, in samples (uint8, rounded), and the run's settings.
import argparse, json, os, subprocess
import numpy as np
import cv2
import torch
import torch.nn.functional as F

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
PNG = os.environ.get("TOS_PNG", os.path.join(ROOT, "png"))
W, H, FPS = 1920, 800, 24
YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
SAMPLES = 24  # along each pixel's path


def load(first, n):
    # Frames first - 1 to first + n (the ones either side too, for the motion), as RGB.
    out = []
    for i in range(first - 1, first + n + 1):
        out.append(cv2.cvtColor(cv2.imread(os.path.join(PNG, f"{i:05d}.png")), cv2.COLOR_BGR2RGB))
    return np.stack(out)


def flows(rgb):
    # Each frame's motion to the next and to the one before, in pixels (DIS on luma).
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in rgb]
    fwd = [dis.calc(g[i], g[i + 1], None) for i in range(1, len(g) - 1)]
    bwd = [dis.calc(g[i], g[i - 1], None) for i in range(1, len(g) - 1)]
    return np.stack(fwd), np.stack(bwd)


def shake(rng, n, length):
    # A wandering camera: per frame, a smooth random path over the exposure, `length`
    # samples long on average, its direction drifting from frame to frame.
    angle = rng.uniform(0, 2 * np.pi) + np.cumsum(rng.normal(0, 0.4, n))
    size = length * np.exp(rng.normal(0, 0.35, n))
    bend = rng.normal(0, 0.6, n)
    return angle, size, bend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="blur")
    ap.add_argument("--runs", default="all", help="test, train or all")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.set)
    os.makedirs(out, exist_ok=True)
    runs = json.load(open(os.path.join(ROOT, "runs.json")))
    pick = {"test": lambda r: r[4], "train": lambda r: not r[4], "all": lambda r: True}[a.runs]
    dev = "cuda"
    for first, n, *_ in filter(pick, runs):
        path = os.path.join(out, f"{first:05d}")
        if os.path.exists(path + ".npz"):
            continue
        rng = np.random.default_rng(first)
        exposure = rng.uniform(0.33, 1.0)  # frames of extra shutter
        shaky = rng.random() < 0.5
        ang, size, bend = shake(rng, n, rng.uniform(2, 14)) if shaky else (np.zeros(n),) * 3
        bpp = rng.uniform(0.15, 0.35)
        rgb = load(first, n)
        fwd, bwd = flows(rgb)
        frames, length = [], []
        ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                                torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
        for t in range(n):
            img = torch.from_numpy(rgb[t + 1]).to(dev).permute(2, 0, 1)[None].float() / 255
            lin = img ** 2.2
            vf = torch.from_numpy(fwd[t]).to(dev)
            vb = torch.from_numpy(bwd[t]).to(dev)
            acc = torch.zeros_like(lin)
            for k in range(SAMPLES):
                tau = ((k + 0.5) / SAMPLES - 0.5) * exposure  # frames, from the middle of the exposure
                d = (vf if tau > 0 else vb) * abs(tau)
                # The camera's path: an arc, centred.
                s = tau / exposure  # -0.5 to 0.5
                th = ang[t] + bend[t] * s
                dx = d[..., 0] + size[t] * s * np.cos(th)
                dy = d[..., 1] + size[t] * s * np.sin(th)
                # What's at this pixel then came from where it is now less its movement.
                gx = (xs - dx) / (W - 1) * 2 - 1
                gy = (ys - dy) / (H - 1) * 2 - 1
                acc += F.grid_sample(lin, torch.stack([gx, gy], -1)[None], mode="bilinear",
                                     padding_mode="border", align_corners=True)
            frames.append(((acc / SAMPLES) ** (1 / 2.2) * 255 + 0.5).clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy())
            # The blur's length: the path from one end of the exposure to the other.
            path_f = np.hypot(*(fwd[t] * exposure / 2).transpose(2, 0, 1))
            path_b = np.hypot(*(bwd[t] * exposure / 2).transpose(2, 0, 1))
            length.append(path_f + path_b + size[t])
        length = np.stack(length)
        mbps = bpp * W * H * FPS / 1e6
        enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                "-r", str(FPS), "-i", "-", "-vf", YUV, "-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr",
                                "-b:v", f"{mbps:.1f}M", "-maxrate", f"{mbps * 1.5:.1f}M", "-bufsize", f"{mbps * 2:.1f}M",
                                "-g", "30", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                                path + ".mp4"], stdin=subprocess.PIPE)
        enc.stdin.write(np.stack(frames).tobytes())
        enc.stdin.close()
        enc.wait()

        def luma(src):
            raw = subprocess.run([FFMPEG, "-v", "error", *src, "-an", "-vf", f"{YUV},extractplanes=y", "-f", "rawvideo",
                                  "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
            return np.frombuffer(raw, np.uint8).reshape(-1, H, W)

        clean = luma(["-framerate", str(FPS), "-start_number", str(first), "-i", os.path.join(PNG, "%05d.png"),
                      "-frames:v", str(n)])
        blurred = luma(["-i", path + ".mp4"])
        mask = length > 1.5
        np.savez(path + ".npz", clean=clean, phone=blurred, mask=np.packbits(mask, axis=-1),
                 blur=np.clip(np.rint(length), 0, 255).astype(np.uint8), first=first, exposure=exposure,
                 shake=float(size.mean()) if shaky else 0.0, mbps=mbps)
        print(f"{first}: exposure {exposure:.2f}, shake {size.mean() if shaky else 0:.1f}, {mbps:.1f} Mb/s; "
              f"blur median {np.median(length):.1f}, over 1.5 on {mask.mean() * 100:.0f}%", flush=True)
    json.dump({"set": a.set, "runs": runs}, open(os.path.join(out, "runs.json"), "w"))


if __name__ == "__main__":
    main()
