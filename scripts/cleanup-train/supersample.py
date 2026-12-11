# Supersampling with Sharpsight's own upscaler: each compressed test run upscaled 2x by a
# trained upscaler (train_upscale.py's checkpoint), then shrunk back to its own size (each
# 2x2 averaged), as the player would do to show a 4K video 2x on a 4K screen. Written as
# ROOT/out-ss-<name>/<first>.npy for score.py's dir: method.
#
#   python supersample.py --ckpt UPSCALE_OUT/u48a.pt [--set compress]
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
sys.path.insert(0, os.environ.get("UPSCALE_SCRIPTS", os.path.join(os.path.dirname(__file__), "..", "upscale-train")))
from train_upscale import make, align  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--set", default="compress")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    net = make(ck)[0].cuda().eval()
    net.load_state_dict(ck["state"])
    name = os.path.splitext(os.path.basename(a.ckpt))[0]
    out = os.path.join(ROOT, f"out-ss-{name}")
    os.makedirs(out, exist_ok=True)
    for first, n, _, _, test, *_ in json.load(open(os.path.join(ROOT, "runs.json"))):
        if not test:
            continue
        low = np.load(os.path.join(ROOT, a.set, f"{first:05d}.npz"))["phone"]
        y = torch.from_numpy(low).cuda().float() / 255
        y = torch.cat([y[:1], y[:1], y])
        res = []
        with torch.no_grad():
            for t in range(len(low)):
                inp = y[t:t + 3][None]
                o = net(align(inp) if ck.get("align") else inp)
                o = F.avg_pool2d(o.clamp(0, 1), 2)[0, 0]
                res.append((o * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
        np.save(os.path.join(out, f"{first:05d}.npy"), np.stack(res))
        print(first, flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
