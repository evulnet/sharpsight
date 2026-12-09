# Does lining frames up (flow.py) make the earlier frames useful for steadying detail?
# On the test runs: synthetic flicker (train_steady.flickery) on the true frames, then
# hand-made steadiers, with and without alignment, against doing nothing. Also how well
# the flow lines up the true frames. With --apply DIR..., writes the aligned steadier's
# output on upscaled runs (DIR-mc/) for score.py.
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import train_upscale as U  # noqa: E402
import train_steady as S  # noqa: E402
from flow import flow, warp  # noqa: E402

ROOT = U.ROOT
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "upscale-bench"))


def hp(x):
    return x - U.blur(x, 1.4)


def flows(low):
    # low: [T, 1, h, w] -> flow to each frame from the one before and two before, at twice
    # the size: [T, 2, 2, 2h, 2w] (the first frames' from themselves).
    T = low.shape[0]
    out = torch.zeros(T, 2, 2, low.shape[2] * 2, low.shape[3] * 2, device=low.device)
    for back in (1, 2):
        for t in range(back, T):
            f = flow(low[t - back:t - back + 1], low[t:t + 1])
            out[t, back - 1] = F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)[0] * 2
    return out


def steady(u, fl, t, mode, k=0.5, tol=6 / 255):
    # u: [T, 1, H, W] upscaled; the frame t steadied.
    cur = u[t:t + 1]
    if t < 2 or mode == "nothing":
        return cur
    prevs = [u[t - 1:t], u[t - 2:t - 1]]
    if mode == "aligned" or mode == "aligned-gated":
        prevs = [warp(p, fl[t, i:i + 1]) for i, p in enumerate(prevs)]
    d = hp(cur)
    ds, ws = [d], [torch.ones_like(d)]
    for p in prevs:
        w = torch.ones_like(d)
        if mode == "aligned-gated":
            # Only where the lined-up frame agrees with this one (coarsely): elsewhere the
            # flow's wrong, or something's come into view.
            err = U.blur((U.blur(p, 1.4) - U.blur(cur, 1.4)).abs(), 2)
            w = (1 - err / tol).clamp(0, 1)
        ds.append(hp(p) * w)
        ws.append(w)
    avg = sum(ds) / sum(ws)
    return cur + k * (avg - d)


def check(a):
    dev = "cuda"
    gen = torch.Generator(device=dev)
    gen.manual_seed(1)
    runs = json.load(open(os.path.join(ROOT, "runs.json")))
    modes = ["nothing", "unaligned", "aligned", "aligned-gated"]
    tot = {m: np.zeros(3) for m in modes}
    warp_err = np.zeros(2)
    for first, n, *_ in runs[:a.runs]:
        low = torch.from_numpy(U.luma(os.path.join(ROOT, "clean", f"{first:05d}.mp4"), U.W // 2, U.H // 2)
                               .copy()).to(dev).float()[:, None] / 255
        clean = torch.from_numpy(np.load(os.path.join(ROOT, "orig", f"{first:05d}.npy"))).to(dev).float()[:, None] / 255
        T = min(len(low), len(clean))
        low, clean = low[:T], clean[:T]
        u = clean if a.no_flicker else S.flickery(low[:, 0][None], clean[:, 0][None], gen)[0][:, None]
        fl = flows(low)
        for t in range(2, T):
            warp_err += [(clean[t - 1] - clean[t]).abs().mean().item(),
                         (warp(clean[t - 1:t], fl[t, 0:1]) - clean[t]).abs().mean().item()]
        for m in modes:
            prev_o = prev_c = None
            for t in range(2, T):
                o = steady(u, fl, t, m)
                c = clean[t:t + 1]
                l1 = (o - c).abs().mean().item()
                det = (hp(o) - hp(c)).abs().mean().item()
                tmp = 0.0 if prev_o is None else ((o - prev_o) - (c - prev_c)).abs().mean().item()
                tot[m] += [l1, det, tmp]
                prev_o, prev_c = o, c
        print(f"run {first}", flush=True)
    print(f"true frames' difference from the one before: as they are {warp_err[0] / warp_err.sum() * 2:.3f} "
          f"(share), lined up {warp_err[1] / warp_err[0]:.3f} of that")
    for m in modes:
        print(f"{m:14s} l1 {tot[m][0] / tot['nothing'][0]:.4f}  detail {tot[m][1] / tot['nothing'][1]:.4f}  "
              f"temp {tot[m][2] / max(tot['nothing'][2], 1e-9):.4f}  (of doing nothing's)")


def apply(a):
    from score import method_y
    dev = "cuda"
    runs = json.load(open(os.path.join(ROOT, "runs.json")))
    for d in a.apply:
        kind = "stream" if "stream" in os.path.basename(d.rstrip("\\/")) else "clean"
        out = f"{d.rstrip(chr(92) + '/')}-mc{a.tag}"
        os.makedirs(out, exist_ok=True)
        for first, *_ in runs:
            up = torch.from_numpy(method_y(f"dir:{d}", kind, first).copy()).to(dev).float()[:, None] / 255
            low = torch.from_numpy(U.luma(os.path.join(ROOT, kind, f"{first:05d}.mp4"), U.W // 2, U.H // 2)
                                   .copy()).to(dev).float()[:, None] / 255
            T = min(len(up), len(low))
            fl = flows(low[:T])
            res = [steady(up, fl, t, "aligned-gated", a.k) for t in range(T)]
            res = torch.cat(res)[:, 0]
            np.save(os.path.join(out, f"{first:05d}.npy"), (res * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--apply", nargs="+", metavar="DIR")
    ap.add_argument("--k", type=float, default=0.5)
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-flicker", action="store_true", help="the true frames as they are: what lining up costs")
    a = ap.parse_args()
    apply(a) if a.apply else check(a)
