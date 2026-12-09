# Does an upscaler trained on SDR video work on HDR (PQ-coded) video? The test runs' luma is
# taken to light (BT.1886, white at 203 nits, as HDR video puts SDR white), coded as PQ in
# 10-bit limited range, upscaled by the network and by bicubic, and scored (PSNR) against the
# originals coded the same way; beside the same in SDR. If the network's gain over bicubic
# holds in PQ, it can upscale HDR video as it is.
#
#   python hdr_check.py NAME [NAME...] [--every 3] [--kind clean]
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from train_upscale import ROOT, W, H, luma, make


def pq(nits):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    y = (nits / 10000).clamp(0, 1) ** m1
    return ((c1 + c2 * y) / (1 + c3 * y)) ** m2


def to_pq(v):
    # 8-bit limited-range luma, as 0..1 of 255, to PQ in 10-bit limited range, as 0..1 of 1023.
    e = ((v * 255 - 16) / 219).clamp(0, 1)
    return (64 + 876 * pq(203 * e ** 2.4)) / 1023


PQ_BLACK = 64 / 1023
GAIN_B = 16 / 255
GAIN = (219 / 255) / (876 / 1023 * pq(torch.tensor(203.0)).item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--kind", default="clean")
    a = ap.parse_args()
    dev = "cuda"
    nets = {}
    for n in a.names:
        ck = torch.load(os.path.join(ROOT, "out", f"{n}.pt"))
        net = make(ck)[0].to(dev).eval()
        net.load_state_dict(ck["state"])
        nets[n] = net
    runs = json.load(open(os.path.join(ROOT, "runs.json")))[::a.every]
    # Squared errors summed per (domain, method), with the sample count; PSNR on 0..1 of the
    # code range (SDR 8-bit limited: 219/255; PQ 10-bit limited: 876/1023).
    err, count = {}, 0
    with torch.no_grad():
        for first, n, *_ in runs:
            low = torch.from_numpy(luma(os.path.join(ROOT, a.kind, f"{first:05d}.mp4"), W // 2, H // 2)).to(dev).float() / 255
            orig = torch.from_numpy(np.load(os.path.join(ROOT, "orig", f"{first:05d}.npy"))).to(dev).float() / 255
            y = torch.cat([low[:1], low[:1], low])
            for t in range(2, min(len(low), len(orig)), 4):
                inp, c = y[t:t + 3][None], orig[t][None, None]
                for dom, f in (("sdr", lambda v: v), ("pq", to_pq)):
                    x, cc = f(inp), f(c)
                    outs = {"bicubic": F.interpolate(x[:, -1:], scale_factor=2, mode="bicubic", align_corners=False)}
                    outs.update({k: net(x) for k, net in nets.items()})
                    if dom == "pq":
                        # Stretched first, so SDR white (203 nits) is where it is in SDR, and back.
                        outs.update({k + "-gain": (net(GAIN_B + GAIN * (x - PQ_BLACK)) - GAIN_B) / GAIN + PQ_BLACK
                                     for k, net in nets.items()})
                    for k, o in outs.items():
                        err[(dom, k)] = err.get((dom, k), 0.0) + ((o.clamp(0, 1) - cc) ** 2).sum().item()
                count += c.numel()
            print(first, flush=True)
    peak = {"sdr": 219 / 255, "pq": 876 / 1023}
    for dom in ("sdr", "pq"):
        base = 10 * np.log10(peak[dom] ** 2 / (err[(dom, "bicubic")] / count))
        row = [f"{dom}: bicubic {base:.2f}"]
        for k in a.names + ([n + "-gain" for n in a.names] if dom == "pq" else []):
            p = 10 * np.log10(peak[dom] ** 2 / (err[(dom, k)] / count))
            row.append(f"{k} {p:.2f} ({p - base:+.2f})")
        print(", ".join(row))


if __name__ == "__main__":
    main()
