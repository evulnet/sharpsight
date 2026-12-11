# Colour in Sharpsight's 2x upscale. Now: each colour upscaled bicubically, plus the
# network's luma change on all three (the colour stays as bicubic made it). Tried: the luma
# change on each colour times that colour's slope against luma, fitted over the 4x4 samples
# the bicubic reads (weighted by nearness, as convert.cu's chroma from luma), trusted as far
# as luma explains the colour there. The slopes' luma always comes to 1 (least squares is
# linear), so luma is as the network made it; only colour edges get the detail too.
#
# On the CPU (no GPU needed): Tears of Steel's test frames ($TOS_PNG, runs from
# $BLUR_TRAIN_DIR/runs.json), shrunk to half in full colour (as if colour came at the
# video's size: the case with least to gain), and a made frame of coloured text.
#
#   python chroma_check.py --ckpt UPSCALE_OUT/u32s1a.pt [--runs 8]
import argparse, json, os, subprocess
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from train_upscale import make, align

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
PNG = os.environ.get("TOS_PNG", "png")
RUNS = os.path.join(os.environ.get("BLUR_TRAIN_DIR", "."), "runs.json")
K = torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)


def rgb(path, size=None):
    vf = ["-vf", f"scale={size[0]}:{size[1]}:flags=lanczos"] if size else []
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, *vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    w, h = size or (1920, 800)
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(h, w, 3).copy()).permute(2, 0, 1).float()[None] / 255


def taps(frac):
    # convert.cu's tent weights for the 4 taps at -1..2 around floor(f), f - floor(f) = frac.
    return [max(2 - abs(i - frac), 0.0) for i in (-1, 0, 1, 2)]


def slopes(low, t_pow=1.0, lo=-1.0, hi=4.0):
    # Per output pixel (2x), each colour's slope against luma over the 4x4 low-res samples
    # around it, blended towards 1 by how much of the colour luma explains; [N, 3, 2h, 2w].
    y = (low * K).sum(1, keepdim=True)
    N, _, h, w = low.shape
    out = torch.ones(N, 3, 2 * h, 2 * w)
    stack = torch.cat([y, low, y * y, y * low, low * low], 1)  # 1 + 3 + 1 + 3 + 3
    for py in (0, 1):
        for px in (0, 1):
            # Output (2x + px) sits at low-res x + (px + 0.5) / 2 - 0.5: frac 0.75 from x - 1
            # for px 0, 0.25 from x for px 1.
            fx, ox = (0.75, -1) if px == 0 else (0.25, 0)
            fy, oy = (0.75, -1) if py == 0 else (0.25, 0)
            wk = torch.tensor(taps(fy))[:, None] * torch.tensor(taps(fx))[None, :]
            wk = (wk / wk.sum()).view(1, 1, 4, 4).repeat(stack.shape[1], 1, 1, 1)
            # The window starts at floor - 1: pad so index x + ox - 1 .. x + ox + 2 is there.
            pad = (1 - ox, 2 + ox, 1 - oy, 2 + oy)
            m = F.conv2d(F.pad(stack, pad, mode="replicate"), wk, groups=stack.shape[1])
            my, mc, myy, myc, mcc = m[:, :1], m[:, 1:4], m[:, 4:5], m[:, 5:8], m[:, 8:11]
            vy = (myy - my * my).clamp(min=0)
            cov = myc - my * mc
            vc = (mcc - mc * mc).clamp(min=0)
            a = cov / (vy + 1e-6)
            t = ((cov * cov / (vy + 1e-6)).sum(1, keepdim=True) / (vc.sum(1, keepdim=True) + 1e-6)).clamp(0, 1)
            t = torch.where(vy > (1.5 / 255) ** 2, t ** t_pow, torch.zeros_like(t))
            a = (1 + t * (a - 1)).clamp(lo, hi)
            a = a + (1 - (a * K).sum(1, keepdim=True))  # luma's change stays the network's
            out[:, :, py::2, px::2] = a
    return out


def score(o, ref):
    o = o.clamp(0, 1)
    def psnr(a, b, mask=None):
        e = (a - b) ** 2
        e = e.mean() if mask is None else (e * mask).sum() / (mask.sum() * a.shape[1] + 1e-9)
        return float(10 * torch.log10(1 / e))
    ycc = lambda x: torch.cat([(x * K).sum(1, keepdim=True), (x[:, 2:3] - (x * K).sum(1, keepdim=True)) / 1.8556,
                                (x[:, 0:1] - (x * K).sum(1, keepdim=True)) / 1.5748], 1)
    a, b = ycc(o), ycc(ref)
    # Colour edges: where the original's chroma changes most (top 5%).
    g = sum((b[:, c:c + 1] - F.avg_pool2d(b[:, c:c + 1], 3, 1, 1, count_include_pad=False)).abs() for c in (1, 2))
    mask = (g >= torch.quantile(g.flatten()[::7], 0.95)).float()
    return psnr(o, ref), psnr(a[:, :1], b[:, :1]), psnr(a[:, 1:], b[:, 1:]), psnr(a[:, 1:], b[:, 1:], mask)


def text_frame():
    img = np.zeros((800, 1920, 3), np.uint8)
    img[:, :640] = (40, 40, 40)
    img[:, 640:1280] = (200, 200, 200)
    img[:, 1280:] = (30, 60, 120)
    cols = [(255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (230, 120, 0)]
    for i, c in enumerate(cols):
        for x0 in (20, 660, 1300):
            cv2.putText(img, "Sharpsight colour 0123", (x0, 90 + i * 120), cv2.FONT_HERSHEY_SIMPLEX, 1.3, c, 2,
                        cv2.LINE_AA)
    return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--runs", type=int, default=8)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location="cpu")
    net = make(ck)[0].eval()
    net.load_state_dict(ck["state"])
    runs = [r for r in json.load(open(RUNS)) if r[4]][:: max(1, 32 // a.runs)][: a.runs]
    cases = []
    for first, n, *_ in runs:
        t = first + n // 2
        frames = [rgb(os.path.join(PNG, f"{t - 2 + i:05d}.png"), (960, 400)) for i in range(3)]
        cases.append((f"run {first}", frames, rgb(os.path.join(PNG, f"{t:05d}.png"))))
    ref = text_frame()
    low = F.interpolate(ref, scale_factor=0.5, mode="area")
    cases.append(("coloured text", [low] * 3, ref))
    variants = {"now": None, "slopes": dict(), "slopes t^2": dict(t_pow=2.0), "slopes 0..3": dict(lo=0.0, hi=3.0)}
    tot = {k: np.zeros(4) for k in variants}
    tot_text = {}
    print(f"{'case':16s} {'variant':12s}  RGB    luma   chroma  colour edges (PSNR)")
    for name, frames, ref in cases:
        ys = torch.cat([(f * K).sum(1, keepdim=True) for f in frames], 1)
        inp = align(ys) if ck.get("align") else ys
        delta = net(inp) - F.interpolate(ys[:, -1:], scale_factor=2, mode="bicubic", align_corners=False)
        base = F.interpolate(frames[-1], scale_factor=2, mode="bicubic", align_corners=False)
        for v, kw in variants.items():
            o = base + delta * (1 if kw is None else slopes(frames[-1], **kw))
            s = np.array(score(o, ref))
            print(f"{name:16s} {v:12s} {s[0]:6.2f} {s[1]:6.2f} {s[2]:6.2f} {s[3]:6.2f}", flush=True)
            if name == "coloured text":
                tot_text[v] = s
            else:
                tot[v] += s / len(runs)
    print("--- Tears of Steel, mean")
    for v in variants:
        print(f"{'':16s} {v:12s} " + " ".join(f"{x:6.2f}" for x in tot[v]))


if __name__ == "__main__":
    main()
