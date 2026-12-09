# Makes noisy versions of the deblur scripts' runs of Tears of Steel's lossless frames:
# what a small sensor in low light, or film grain, does to video. Then it's encoded as
# HEVC, at a phone's or a stream's bitrate. The same format as ../blur-train/blur.py's, so
# ../blur-train/train_deblur.py and score.py take it as they are (--set noise).
#
#   python noise.py [--set noise] [--runs all]
#
# Each run gets one kind of noise, drawn from a range:
# - none (a tenth of the runs), so the network learns to leave clean video alone;
# - sensor noise (most): in linear light, each colour's own, its variance rising with the
#   light (shot noise) on top of a floor (read noise), a little blurred (as demosaicing
#   does), so there's colour noise as well as light and dark;
# - film grain: in the encoded values, mostly the same on all three colours, in clumps of
#   a sample or two.
#
# For each run in ROOT/runs.json: ROOT/<set>/<first>.mp4, and <first>.npz with "clean" and
# "phone" (the noisy version's) luma (uint8 [frames, H, W], BT.709 limited range), "mask":
# where the picture moves (packed bits), and the run's settings.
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


def gauss(x, s):
    if s <= 0:
        return x
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = (k / k.sum()).view(1, 1, 1, -1).repeat(x.shape[1], 1, 1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k, groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.transpose(-1, -2), groups=x.shape[1])


def correlated(shape, s, gen, dev):
    # Unit-variance noise, blurred by s samples (then scaled back to unit variance).
    n = torch.randn(shape, generator=gen, device=dev)
    if s <= 0:
        return n
    n = gauss(n, s)
    return n / n.std()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="noise")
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
        rng = np.random.default_rng(first + 7)
        gen = torch.Generator(device=dev).manual_seed(int(first))
        u = rng.random()
        kind = "none" if u < 0.1 else "sensor" if u < 0.7 else "grain"
        shot = float(np.exp(rng.uniform(np.log(2e-4), np.log(6e-3))))
        read = float(np.exp(rng.uniform(np.log(1e-6), np.log(2e-4))))
        demosaic = rng.uniform(0.3, 0.8)
        grain = rng.uniform(0.012, 0.045)
        clump = rng.uniform(0.4, 1.1)
        mono = rng.uniform(0.7, 1.0)
        bpp = rng.uniform(0.15, 0.6)
        frames = []
        for i in range(first, first + n):
            rgb = cv2.cvtColor(cv2.imread(os.path.join(PNG, f"{i:05d}.png")), cv2.COLOR_BGR2RGB)
            img = torch.from_numpy(rgb).to(dev).permute(2, 0, 1)[None].float() / 255
            if kind == "sensor":
                lin = img ** 2.2
                sd = (shot * lin + read).sqrt()
                lin = lin + sd * correlated(lin.shape, demosaic, gen, dev)
                img = lin.clamp(0, 1) ** (1 / 2.2)
            elif kind == "grain":
                g1 = correlated((1, 1, H, W), clump, gen, dev)
                g3 = correlated((1, 3, H, W), clump, gen, dev)
                g = mono * g1 + (1 - mono) * g3
                # Strongest in the middle tones, as film's.
                img = img + grain * g * (4 * img * (1 - img)).clamp_min(0.15)
            frames.append((img.clamp(0, 1) * 255 + 0.5).byte()[0].permute(1, 2, 0).cpu().numpy())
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
        noisy = luma(["-i", path + ".mp4"])
        # Where it moves: the clean frames' change from the one before, smoothed.
        c = clean.astype(np.float32)
        diff = np.abs(np.diff(c, axis=0, prepend=c[:1]))
        mask = np.stack([cv2.GaussianBlur(d, (0, 0), 3) > 4 for d in diff])
        noise_sd = float((noisy.astype(np.float32) - c).std())
        np.savez(path + ".npz", clean=clean, phone=noisy, mask=np.packbits(mask, axis=-1), first=first, kind=kind,
                 shot=shot, read=read, grain=grain, mbps=mbps, noise_sd=noise_sd)
        print(f"{first}: {kind}, {mbps:.1f} Mb/s, noise left {noise_sd:.2f} codes, moving {mask.mean() * 100:.0f}%",
              flush=True)
    json.dump({"set": a.set, "runs": runs}, open(os.path.join(out, "runs.json"), "w"))


if __name__ == "__main__":
    main()
