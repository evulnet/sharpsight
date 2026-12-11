# Scores ways of making in-between frames on the held-out groups (groups.py), against the
# film's real frames.
#
#   python score.py [--methods repeat,blend,dis] [--hw DIR] [--limit N]
#
# Methods:
#   repeat  the nearer frame (what's shown with no interpolation)
#   blend   the two frames mixed by t
#   dis     interp.py's interpolation on OpenCV's DIS flow (a stand-in)
#   hw      the same on the GPU's flow hardware's, saved by `sharpsight flow-test --pairs`
#           into --hw DIR (needs the GPU once, to save it)
#   net     train_interp.py's network (--net NAME) on the hardware's flow (at grid 2)
#
# Scores: PSNR of luma (BT.709, values as stored) over the frame less a 16-pixel border,
# and over the edges of moving things only, where interpolation goes wrong: pixels within
# 4 of where the flow (DIS, A to B, the same for every method) changes by more than a pixel
# a pixel, with motion of over a pixel there. By t, PSNR of the error over all targets
# (pooled), and the mean of each target's PSNR (an exact frame counts as 100 dB there, so a
# few still or black frames sway it: pooled is the one to go by).
import argparse, json, os
import numpy as np
import cv2

import interp

ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
PNG = os.environ.get("TOS_PNG", os.path.join(ROOT, "png"))
BORDER = 16


def frame(n):
    img = cv2.imread(os.path.join(PNG, f"{n:05d}.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{n:05d}.png")
    return img[..., ::-1].astype(np.float32)


def luma(rgb):
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def edges_mask(f01):
    """Where moving things' edges are, from the flow A to B."""
    gx = cv2.Sobel(f01, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(f01, cv2.CV_32F, 0, 1, ksize=3) / 8
    change = np.sqrt((gx ** 2).sum(-1) + (gy ** 2).sum(-1))
    moving = np.hypot(f01[..., 0], f01[..., 1]) > 1
    m = ((change > 1.0) & cv2.dilate(moving.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).astype(np.uint8)
    return cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(bool)


def psnr(err2):
    return 10 * np.log10(255 ** 2 / max(err2, 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="repeat,blend,dis")
    ap.add_argument("--hw", help="the hardware's saved flow")
    ap.add_argument("--limit", type=int, default=0, help="score only this many groups")
    ap.add_argument("--net", help="train_interp.py's network, by name (needs --hw)")
    a = ap.parse_args()
    methods = a.methods.split(",")
    if a.hw and "hw" not in methods:
        methods.append("hw")
    net = None
    if a.net:
        import train_interp
        net = train_interp.load(a.net)
        methods.append("net")
    groups = [g for g in json.load(open(os.path.join(ROOT, "interp", "groups.json"))) if g["test"]]
    if a.limit:
        groups = groups[:: max(1, len(groups) // a.limit)][: a.limit]
    masks_dir = os.path.join(ROOT, "interp", "masks2")
    os.makedirs(masks_dir, exist_ok=True)
    # method -> t -> list of (whole, edges) mean squared errors
    scores = {m: {} for m in methods}
    edge_share = []
    for gi, g in enumerate(groups):
        fa, fb = frame(g["a"]), frame(g["b"])
        h, w = fa.shape[:2]
        ga, gb = interp.grey(fa), interp.grey(fb)
        mpath = os.path.join(masks_dir, f"{g['a']:05d}_{g['b']:05d}.npy")
        flows = {}
        if "dis" in methods or not os.path.exists(mpath):
            flows["dis"] = (interp.dis_flow(ga, gb), interp.dis_flow(gb, ga))
        if "hw" in methods or net:
            p = lambda x, y: os.path.join(a.hw, f"{x:05d}_{y:05d}.npy")
            raw = (np.load(p(g["a"], g["b"])), np.load(p(g["b"], g["a"])))
            flows["hw"] = tuple(interp.to_full(r.astype(np.float32) / 32, w, h) for r in raw)
        if os.path.exists(mpath):
            mask = np.unpackbits(np.load(mpath), axis=-1, count=w).astype(bool)
        else:
            mask = edges_mask(flows["dis"][0])
            np.save(mpath, np.packbits(mask, axis=-1))
        inner = np.zeros((h, w), bool)
        inner[BORDER:-BORDER, BORDER:-BORDER] = True
        edges = mask & inner
        edge_share.append(edges.mean() / inner.mean())
        for target, t in g["targets"]:
            truth = luma(frame(target))
            for m in methods:
                if m == "repeat":
                    out = fa if t < 0.5 else fb if t > 0.5 else (fa if target - g["a"] <= g["b"] - target else fb)
                elif m == "blend":
                    out = (1 - t) * fa + t * fb
                elif m == "net":
                    out = train_interp.interpolate(net, fa, fb, *raw, t)
                else:
                    out = interp.interpolate(fa, fb, *flows[m], t)
                e2 = (luma(np.clip(out, 0, 255)) - truth) ** 2
                whole = e2[inner].mean()
                edge = e2[edges].mean() if edges.any() else np.nan
                scores[m].setdefault(round(t, 3), []).append((whole, edge))
        if (gi + 1) % 20 == 0:
            print(f"{gi + 1} of {len(groups)} groups", flush=True)
    ts = sorted({t for m in methods for t in scores[m]})
    print(f"\n{len(groups)} held-out groups; edges of moving things are {np.mean(edge_share) * 100:.1f}% of the frame")
    head = "method".ljust(8) + "".join(f"  t={t:<6.3f}whole  edges" for t in ts) + "      all: whole  edges"
    pooled = lambda v: (psnr(np.mean([x for x, _ in v])), psnr(np.nanmean([y for _, y in v])))
    meaned = lambda v: (np.mean([psnr(x) for x, _ in v]), np.nanmean([psnr(y) for _, y in v if not np.isnan(y)]))
    for title, how in (("pooled (PSNR of the error over all targets)", pooled), ("mean of each target's PSNR", meaned)):
        print(f"\n{title}\n{head}")
        for m in methods:
            row = m.ljust(8)
            alls = []
            for t in ts:
                alls += scores[m][t]
                row += f"  {'':8}" + " ".join(f"{v:6.2f}" for v in how(scores[m][t]))
            row += f"           " + " ".join(f"{v:6.2f}" for v in how(alls))
            print(row)


if __name__ == "__main__":
    main()
