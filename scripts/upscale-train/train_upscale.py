# Trains a 2x upscaler for luma: from the frame and the two before it (so a player needn't
# wait for the next one), at the low-res size, twice the size. The aim is VSR's sharpness
# with detail that stays put from frame to frame (VSR's comes and goes: see
# docs/research.md). It's added to a plain bicubic upscale of the frame, so it only learns
# what that misses.
#
# The network works at half the low-res size (each 2x2 of samples, three frames, as 12
# channels), so a few dilated layers see far enough for things that move, and it costs
# about what the deblurring network does at the same picture size; its output's put back
# at twice the low-res size (each half-size sample becomes 4x4 outputs).
#
#   python train_upscale.py --name u32 [--width 32] [--steps 40000]
#   python train_upscale.py --name u32 --apply   (test runs, to ROOT/out-<name>-<kind>/)
#   python train_upscale.py --name u32 --header  (its weights for upscale.cu, ROOT/out/<name>.h)
#
# With --scale 1, it's a clean-up at the low-res size instead (compression's damage taken
# off, for VSR to upscale after): aimed at the clean kind, and --apply writes each test run
# as a lossless file (FFV1) to upscale.
#
# Data: ../upscale-bench/make_lowres.py, with --train for the training runs and without
# for the test ones, and make_extra.py for other films (--sets); ROOT is $UPSCALE_BENCH_DIR. Score with ../upscale-bench/score.py.
#
# Losses: L1, more where it moves; L1 on the fine detail alone (the right detail, not only
# as strong); and frame to frame change matching the original's (so what's made up
# doesn't shimmer).
import argparse, json, os, subprocess, time, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("UPSCALE_BENCH_DIR", "upscale-bench-data")
W, H = 1920, 800
P = 96  # patch size, low-res samples
TRAIN_KINDS = ("clean", "mid", "stream", "hevc")
# The raw frames piped to FFmpeg are BT.709 video, as the encodes are tagged (untagged,
# FFmpeg would convert them on the way).
COLOUR = ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]


class Net(nn.Module):
    def __init__(self, width=32, dilations=(1, 2, 4, 8, 4, 2, 1), frames=3, unshuffle=2, scale=2, skip=False):
        super().__init__()
        self.frames, self.s, self.scale, self.skip = frames, unshuffle, scale, skip
        self.first = nn.Conv2d(frames * unshuffle ** 2, width, 3, padding=1)
        self.mids = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in dilations)
        self.last = nn.Conv2d(width, (scale * unshuffle) ** 2, 3, padding=1)
        for c in [self.first, *self.mids]:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            nn.init.zeros_(c.bias)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, y):  # y: [N, frames, h, w], 0..1 (the last is the one upscaled); [N, 1, 2h, 2w]
        x = y - 0.5
        if self.s > 1:
            x = F.pixel_unshuffle(x, self.s)
        x = f = F.relu(self.first(x))
        for c in self.mids:
            x = F.relu(c(x))
        if self.skip:
            x = x + f
        base = y[:, -1:]
        if self.scale > 1:
            base = F.interpolate(base, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + F.pixel_shuffle(self.last(x), self.scale * self.s) / 8


def blur(x, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def luma(path, w, h):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-an", "-vf", "extractplanes=y", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def pool(sets, per_run, rng, scale):
    # Patches of four frames in a row (two outputs, each from its three), from each kind of
    # each training run of each set (ROOT/<set>, as make_lowres.py --train or make_extra.py
    # writes them); flat ones mostly skipped (there's nothing to learn from them).
    L, C = [], []
    for set_ in sets:
        L, C = pool_set(os.path.join(ROOT, set_), per_run, rng, L, C, scale)
    t = lambda a: torch.from_numpy(np.stack(a))
    return t(L), t(C)


def pool_set(root, per_run, rng, L, C, scale):
    # With scale 1 (clean-up at the low-res size), what's aimed for is the clean kind.
    for first, n, *_ in json.load(open(os.path.join(root, "runs.json"))):
        orig = np.load(os.path.join(root, "orig", f"{first:05d}.npy"))
        h, w = orig.shape[1] // 2, orig.shape[2] // 2
        if scale == 1:
            orig = luma(os.path.join(root, "clean", f"{first:05d}.mp4"), w, h)
        for kind in TRAIN_KINDS:
            low = luma(os.path.join(root, kind, f"{first:05d}.mp4"), w, h)
            m = min(len(low), len(orig))
            got = 0
            while got < per_run:
                t = int(rng.integers(0, m - 3))
                y0, x0 = int(rng.integers(0, h - P)) // 2 * 2, int(rng.integers(0, w - P)) // 2 * 2
                c = orig[t:t + 4, scale * y0:scale * (y0 + P), scale * x0:scale * (x0 + P)]
                if c[-1].std() < 3 and rng.random() < 0.8:
                    continue
                L.append(low[t:t + 4, y0:y0 + P, x0:x0 + P])
                C.append(c)
                got += 1
        print(root, first, flush=True)
    return L, C


def align(y):
    # y: [N, 3, h, w] -> the two earlier frames lined up with the last (flow.py's flow).
    from flow import flow, warp
    N, T, h, w = y.shape
    cur = y[:, 2:3].float()
    out = [warp(y[:, i:i + 1].float(), flow(y[:, i:i + 1].float(), cur)) for i in range(2)]
    return torch.cat(out + [cur], 1).to(y.dtype)


def losses(net, low, clean, a):
    # low: [N, 4, P, P], clean: [N, 4, 2P, 2P] (frames t to t + 3); the outputs are frames
    # t + 2 and t + 3, each from it and the two before.
    N = low.shape[0]
    inp = torch.cat([low[:, 0:3], low[:, 1:4]])
    if getattr(a, "align", False):
        inp = align(inp)
    o = net(inp)[:, 0]
    c = torch.cat([clean[:, 2], clean[:, 3]])
    prev = torch.cat([clean[:, 1], clean[:, 2]])
    moving = (blur((c - prev).abs()[:, None], 2)[:, 0] > 4 / 255).float()
    wgt = 1 + a.moving * moving
    l1 = ((o - c).abs() * wgt).mean()
    do, dc = o[:, None] - blur(o[:, None], 1.4), c[:, None] - blur(c[:, None], 1.4)
    detail = ((do - dc).abs()[:, 0] * wgt).mean()
    o2, c2 = o.view(2, N, *o.shape[1:]), c.view(2, N, *c.shape[1:])
    temp = ((o2[1] - o2[0]) - (c2[1] - c2[0])).abs().mean()
    return l1 + a.detail * detail + a.temp * temp, (l1.item(), detail.item(), temp.item())


def make(ck_or_args):
    g = ck_or_args.get if isinstance(ck_or_args, dict) else lambda k, d=None: getattr(ck_or_args, k, d)
    dil = g("dilations")
    dil = tuple(int(d) for d in dil.split(",")) if isinstance(dil, str) else tuple(dil)
    return Net(g("width"), dil, unshuffle=g("unshuffle", 2), scale=g("scale", 2), skip=g("skip", False)), dil


def train(a):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    dev = "cuda"
    t0 = time.time()
    L, C = pool(a.sets.split(","), a.per_run, rng, a.scale)
    print(f"{len(L)} patches in {time.time() - t0:.0f} s", flush=True)
    net, dil = make(a)
    net = net.to(dev)
    print(f"{sum(p.numel() for p in net.parameters())} weights", flush=True)
    # How much the network changes the picture (its last layer's output, as codes), for the
    # dead check below.
    added = [None]
    net.last.register_forward_hook(lambda m, i, o: added.__setitem__(0, o.detach().abs().float().mean()))
    opt = torch.optim.Adam(net.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    run = np.zeros(3)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        idx = torch.from_numpy(rng.integers(0, len(L), a.batch))
        lo = L[idx].to(dev).float() / 255
        c = C[idx].to(dev).float() / 255
        if rng.random() < 0.5:
            lo, c = lo.flip(-1), c.flip(-1)
        if rng.random() < 0.5:
            lo, c = lo.flip(-2), c.flip(-2)
        if rng.random() < 0.5:
            lo, c = lo.transpose(-1, -2), c.transpose(-1, -2)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = losses(net, lo, c, a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * np.array(parts)
        if step % 1000 == 0 or step in (100, 300):
            print(f"{step}: l1 {run[0]:.5f} detail {run[1]:.5f} temp {run[2]:.5f} "
                  f"adds {added[0].item() / 8 * 255:.2f} codes ({(time.time() - t0) / step * 1000:.0f} ms a step)", flush=True)
        # A network whose ReLUs have all gone quiet passes nothing to its last layer, which
        # then barely moves: the output is the input, give or take a fraction of a code.
        # Stop and say so (not before a quarter of the way: some start late).
        if step in (a.steps // 4, a.steps) and (change := added[0].item() / 8 * 255) < 0.05:
            sys.exit(f"{a.name}: the network has gone dead at step {step} (it changes the picture by "
                     f"{change:.3f} of a code on average). Try a lower --lr, or fewer or shallower layers.")
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    torch.save({"state": net.state_dict(), "width": a.width, "dilations": dil, "unshuffle": a.unshuffle,
                "scale": a.scale, "skip": a.skip, "align": a.align, "args": vars(a)}, os.path.join(ROOT, "out", f"{a.name}.pt"))


def apply(a):
    dev = "cuda"
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"))
    net = make(ck)[0].to(dev).eval()
    net.load_state_dict(ck["state"])
    for kind in ("clean", "stream"):
        out = os.path.join(ROOT, f"out-{a.name}-{kind}")
        os.makedirs(out, exist_ok=True)
        for first, n, *_ in json.load(open(os.path.join(ROOT, "runs.json"))):
            low = luma(os.path.join(ROOT, kind, f"{first:05d}.mp4"), W // 2, H // 2)
            y = torch.from_numpy(low).to(dev).float() / 255
            # The start: the first frame for the ones missing (as a player does after a seek).
            y = torch.cat([y[:1], y[:1], y])
            res = []
            with torch.no_grad():
                for t in range(len(low)):
                    inp = y[t:t + 3][None]
                    o = net(align(inp) if ck.get("align") else inp)[0, 0]
                    res.append((o * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
            if net.scale == 1:
                lossless(os.path.join(ROOT, kind, f"{first:05d}.mp4"), np.stack(res),
                         os.path.join(out, f"{first:05d}.mkv"))
            else:
                np.save(os.path.join(out, f"{first:05d}.npy"), np.stack(res))
        print(f"wrote {out}", flush=True)


def lossless(src, y, out):
    # A cleaned-up run as a file to upscale: its luma `y` with `src`'s colour, as FFV1.
    n, h, w = y.shape
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    yuv = np.frombuffer(raw, np.uint8).reshape(-1, h * w * 3 // 2)[:n].copy()
    yuv[:, :h * w] = y.reshape(n, -1)
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}",
                    *COLOUR, "-color_range", "tv", "-framerate", "24", "-i", "-", "-c:v", "ffv1", *COLOUR, "-color_range", "tv", out], input=yuv.tobytes(), check=True)


def header(a):
    # The weights for upscale.cu, laid out as train_deblur.py's --header lays them (B
    # fragments for mma.sync's m16n8k8: tap, 8 input channels, 8 output channels, lane),
    # with UPSCALE_ names. Input channels padded to a multiple of 16, outputs to 8.
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"), map_location="cpu")
    st = ck["state"]
    if ck.get("scale", 2) != 2 or ck.get("unshuffle", 2) not in (1, 2):
        raise SystemExit("upscale.cu takes 2x networks, working at half size or the low-res size")
    names = ["first"] + [f"mids.{i}" for i in range(len(ck["dilations"]))] + ["last"]
    lines = [f"// Generated by scripts/upscale-train/train_upscale.py --name {a.name} --header",
             "#pragma once",
             f"#define UPSCALE_WIDTH {ck['width']}",
             f"#define UPSCALE_SKIP {int(ck.get('skip', False))}",
             f"#define UPSCALE_UNSHUFFLE {ck.get('unshuffle', 2)}"]
    for li, n in enumerate(names):
        w, b = st[f"{n}.weight"].float().numpy(), st[f"{n}.bias"].float().numpy()
        co, ci = w.shape[:2]
        CI, CO = -(-ci // 16) * 16, -(-co // 8) * 8
        wp = np.zeros((CO, CI, 9), np.float32)
        wp[:co, :ci] = w.reshape(co, ci, 9)
        bp = np.zeros(CO, np.float32)
        bp[:co] = b
        frag = []
        for k in range(9):
            for ks in range(CI // 8):
                for nt in range(CO // 8):
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        o, i = nt * 8 + g, ks * 8 + t * 2
                        h = np.array([wp[o, i, k], wp[o, i + 1, k]], np.float16).view(np.uint16)
                        frag.append(int(h[0]) | int(h[1]) << 16)
        lines.append(f"// layer {li}: {ci} -> {co} (as {CI} -> {CO})")
        lines.append(f"__device__ const unsigned UPSCALE_W{li}[{len(frag)}] = {{{','.join(f'0x{v:08x}u' for v in frag)}}};")
        lines.append(f"__device__ const float UPSCALE_B{li}[{CO}] = {{{', '.join(f'{v:.8e}f' for v in bp)}}};")
    nm = len(ck["dilations"])
    lines.append(f"#define UPSCALE_MID_COUNT {nm}")
    lines.append("#define UPSCALE_MIDS(X) " + " ".join(f"X({i}, {d}, {i + 1})" for i, d in enumerate(ck["dilations"])))
    lines.append(f"#define UPSCALE_WLAST UPSCALE_W{nm + 1}")
    lines.append(f"#define UPSCALE_BLAST UPSCALE_B{nm + 1}")
    out = os.path.join(ROOT, "out", f"{a.name}.h")
    open(out, "w", newline="\n").write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dilations", default="1,2,4,8,4,2,1")
    ap.add_argument("--unshuffle", type=int, default=2, help="1: works at the low-res size itself")
    ap.add_argument("--moving", type=float, default=2.0, help="extra L1 weight where it moves")
    ap.add_argument("--detail", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per-run", type=int, default=60, help="patches from each kind of each run")
    ap.add_argument("--scale", type=int, default=2, help="1: a clean-up at the low-res size (for VSR after)")
    ap.add_argument("--skip", action="store_true", help="the first layer's output added to the last's input")
    ap.add_argument("--sets", default="train", help="training sets in ROOT, comma separated")
    ap.add_argument("--align", action="store_true", help="the earlier frames lined up with the last (flow.py)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--header", action="store_true", help="the weights for crates/ss-cuda/kernels/upscale.cu")
    a = ap.parse_args()
    header(a) if a.header else apply(a) if a.apply else train(a)
