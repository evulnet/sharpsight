# Trains the frame interpolation network (docs/roadmap.md, B6, step 3): it corrects the
# optical flow hardware's motion and decides which frame to trust where, on top of
# interp.py's baseline, which it starts out as exactly.
#
# At the flow's grid (half size: the hardware's grid 2 on the full frame), from the two
# frames' grey moved to time t, the motion to each (Super SloMo's approximation, as
# interp.py), how far the flow and the flow back disagree, and t, a small network gives a
# correction to each motion and a mask (the log of how much more frame A's trusted than
# B's, added to the baseline's, which comes from the disagreement). Those are spread to
# full size and the frames moved and blended there, in colour, as the player's kernel will.
#
#   python train_interp.py --name i32 --hw FLOWS [--width 32] [--steps 30000]
#   python score.py --hw FLOWS --net i32        (scores it beside the baseline)
#   python train_interp.py --name i32 --header  (its weights for the kernel, ROOT/out/<name>.h)
#
# Needs PyTorch with CUDA to train; scoring runs on the CPU. Data as groups.py's
# (ROOT/interp/groups.json), the hardware's flow saved by `sharpsight flow-test --pairs`
# at grid 2, and the frames in $TOS_PNG.
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
PNG = os.environ.get("TOS_PNG", os.path.join(ROOT, "png"))
P = 256  # patch, full-size pixels (the network sees half: 128)
MARGIN = 32  # not scored: what's moved in from outside the patch isn't there
SIGMA = 1.5  # interp.py's


def warp(img, flow):
    """img [N, C, H, W] sampled at each pixel plus flow ([N, 2, H, W], in img's pixels),
    bilinear, edges held (cv2.remap's, and the kernel's)."""
    n, _, h, w = img.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=img.device, dtype=img.dtype),
                            torch.arange(w, device=img.device, dtype=img.dtype), indexing="ij")
    x = (gx + flow[:, 0]) * (2 / max(w - 1, 1)) - 1
    y = (gy + flow[:, 1]) * (2 / max(h - 1, 1)) - 1
    return F.grid_sample(img, torch.stack([x, y], -1), mode="bilinear", padding_mode="border", align_corners=True)


def luma(rgb):
    return 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]


class Net(nn.Module):
    IN = 10

    def __init__(self, width=32, dilations=(1, 2, 4, 8, 4, 2, 1)):
        super().__init__()
        self.first = nn.Conv2d(self.IN, width, 3, padding=1)
        self.mids = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in dilations)
        self.last = nn.Conv2d(width, 5, 3, padding=1)
        for c in [self.first, *self.mids]:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            nn.init.zeros_(c.bias)
        # Zero: it starts as the baseline.
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        self.slope = 0.0

    def features(self, a, b, f01, f10, t):
        """a, b [N, 3, H, W] 0..1; f01, f10 [N, 2, H/2, W/2] full-size pixels; t [N].
        The network's input, and what the output's added to."""
        t = t.view(-1, 1, 1, 1)
        ga, gb = F.avg_pool2d(luma(a), 2), F.avg_pool2d(luma(b), 2)
        ft0 = -(1 - t) * t * f01 + t * t * f10
        ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10

        def disagreement(fwd, back, ft):
            f = warp(fwd, ft / 2)
            r = warp(back, ft / 2 + f / 2)
            return (f + r).norm(dim=1, keepdim=True)

        ea, eb = disagreement(f01, f10, ft0), disagreement(f10, f01, ft1)
        wa, wb = warp(ga, ft0 / 2), warp(gb, ft1 / 2)
        x = torch.cat([wa - 0.5, wb - 0.5, wa - wb, ft0 / 16, ft1 / 16,
                       ea.clamp(max=8) / 4, eb.clamp(max=8) / 4, t.expand_as(wa)], 1)
        # The baseline's mask: weights (1 - t) e^-(ea/s)^2 and t e^-(eb/s)^2, as the log of
        # their ratio less the part from t (put back in blending).
        prior = ((eb * eb - ea * ea) / (SIGMA * SIGMA)).clamp(-20, 20)
        return x, ft0, ft1, prior

    def forward(self, a, b, f01, f10, t):
        x, ft0, ft1, prior = self.features(a, b, f01, f10, t)
        h = F.leaky_relu(self.first(x), self.slope)
        for c in self.mids:
            h = F.leaky_relu(c(h), self.slope)
        o = self.last(h)
        ft0 = ft0 + 8 * o[:, 0:2]
        ft1 = ft1 + 8 * o[:, 2:4]
        logit = prior + 4 * o[:, 4:5]
        return blend(a, b, ft0, ft1, logit, t), o


def blend(a, b, ft0, ft1, logit, t):
    """The full-size frame at t from the half-size motion to each frame and mask."""
    size = a.shape[-2:]
    up = lambda x: F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    t = t.view(-1, 1, 1, 1)
    sa, sb = warp(a, up(ft0)), warp(b, up(ft1))
    m = torch.sigmoid(up(logit))
    wa, wb = (1 - t) * m, t * (1 - m)
    return (wa * sa + wb * sb) / (wa + wb).clamp(min=1e-6)


def frame(n):
    import cv2
    img = cv2.imread(os.path.join(PNG, f"{n:05d}.png"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{n:05d}.png")
    return np.ascontiguousarray(img[..., ::-1])


def hw(dir_, x, y):
    return np.load(os.path.join(dir_, f"{x:05d}_{y:05d}.npy"))  # int16 [h, w, 2], S10.5


def edges(f01):
    """Where moving things' edges are (score.py's mask, at the flow's grid): [h, w] bool."""
    import cv2
    f = f01.astype(np.float32) / 32
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8
    # Per grid cell of 2 pixels: a change of 2 a cell is score.py's 1 a pixel.
    change = np.sqrt((gx ** 2).sum(-1) + (gy ** 2).sum(-1))
    moving = np.hypot(f[..., 0], f[..., 1]) > 1
    m = (change > 2.0) & cv2.dilate(moving.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)


def pool(a, rng):
    """Patches of the training groups: frames A and B, one target and its t, and the flows
    (at half size), mostly around moving edges."""
    groups = [g for g in json.load(open(os.path.join(ROOT, "interp", "groups.json"))) if not g["test"]]
    if a.limit:
        groups = groups[:: max(1, len(groups) // a.limit)][: a.limit]
    A, B, T, TT, F01, F10, M = [], [], [], [], [], [], []
    t0 = time.time()
    for gi, g in enumerate(groups):
        fa, fb = frame(g["a"]), frame(g["b"])
        f01, f10 = hw(a.hw, g["a"], g["b"]), hw(a.hw, g["b"], g["a"])
        H, W = fa.shape[:2]
        assert f01.shape[:2] == (H // 2, W // 2), f"flow at grid 2 wanted, not {f01.shape}"
        e = edges(f01)
        targets = [(frame(n), t) for n, t in g["targets"]]
        cand = np.argwhere(e[::4, ::4]) * 4
        for _ in range(a.per_group):
            if len(cand) and rng.random() < 0.8:
                cy, cx = cand[rng.integers(len(cand))] * 2
            else:
                cy, cx = rng.integers(0, H), rng.integers(0, W)
            y0 = int(np.clip(cy - P // 2, 0, H - P)) // 2 * 2
            x0 = int(np.clip(cx - P // 2, 0, W - P)) // 2 * 2
            ft, t = targets[rng.integers(len(targets))]
            sl = (slice(y0, y0 + P), slice(x0, x0 + P))
            hs = (slice(y0 // 2, y0 // 2 + P // 2), slice(x0 // 2, x0 // 2 + P // 2))
            A.append(fa[sl]); B.append(fb[sl]); T.append(ft[sl]); TT.append(t)
            F01.append(f01[hs]); F10.append(f10[hs]); M.append(e[hs])
        if (gi + 1) % 200 == 0:
            print(f"{gi + 1} of {len(groups)} groups ({time.time() - t0:.0f} s)", flush=True)
    s = lambda x: torch.from_numpy(np.stack(x))
    return s(A), s(B), s(T), torch.tensor(TT, dtype=torch.float32), s(F01), s(F10), s(M)


def augment(rng, a, b, tgt, t, f01, f10, m):
    """Flips, a turn and time backwards: motion any way. Images [N, C, H, W]; flows'
    channels x, y."""
    if rng.random() < 0.5:
        a, b, tgt, m = a.flip(-1), b.flip(-1), tgt.flip(-1), m.flip(-1)
        f01, f10 = f01.flip(-1) * torch.tensor([-1.0, 1.0], device=a.device).view(1, 2, 1, 1), \
            f10.flip(-1) * torch.tensor([-1.0, 1.0], device=a.device).view(1, 2, 1, 1)
    if rng.random() < 0.5:
        a, b, tgt, m = a.flip(-2), b.flip(-2), tgt.flip(-2), m.flip(-2)
        f01, f10 = f01.flip(-2) * torch.tensor([1.0, -1.0], device=a.device).view(1, 2, 1, 1), \
            f10.flip(-2) * torch.tensor([1.0, -1.0], device=a.device).view(1, 2, 1, 1)
    if rng.random() < 0.5:
        tr = lambda x: x.transpose(-1, -2)
        a, b, tgt, m = tr(a), tr(b), tr(tgt), tr(m)
        f01, f10 = tr(f01).flip(1), tr(f10).flip(1)
    if rng.random() < 0.5:
        a, b, f01, f10, t = b, a, f10, f01, 1 - t
    return a, b, tgt, t, f01, f10, m


def blur(x, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = (k / k.sum()).repeat(x.shape[1], 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(-1, 1, 1, 2 * r + 1), groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(-1, 1, 2 * r + 1, 1), groups=x.shape[1])


def train(a):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    dev = "cuda"
    A, B, T, TT, F01, F10, M = pool(a, rng)
    print(f"{len(A)} patches", flush=True)
    dil = tuple(int(d) for d in a.dilations.split(","))
    net = Net(a.width, dil).to(dev)
    print(f"{sum(p.numel() for p in net.parameters())} weights", flush=True)
    opt = torch.optim.Adam(net.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    run = np.zeros(3)
    inner = (slice(None), slice(None), slice(MARGIN, P - MARGIN), slice(MARGIN, P - MARGIN))
    t0 = time.time()
    for step in range(1, a.steps + 1):
        net.slope = a.leaky * max(0.0, 1 - step / (a.steps / 2))
        idx = torch.from_numpy(rng.integers(0, len(A), a.batch))
        img = lambda x: x[idx].to(dev).permute(0, 3, 1, 2).float() / 255
        fl = lambda x: x[idx].to(dev).permute(0, 3, 1, 2).float() / 32
        fa, fb, tgt = img(A), img(B), img(T)
        f01, f10 = fl(F01), fl(F10)
        m = M[idx].to(dev).float()[:, None]
        t = TT[idx].to(dev)
        fa, fb, tgt, t, f01, f10, m = augment(rng, fa, fb, tgt, t, f01, f10, m)
        mw = F.interpolate(m, scale_factor=2, mode="nearest")
        with torch.autocast("cuda", torch.bfloat16):
            out, o = net(fa, fb, f01, f10, t)
        out = out.float()
        wgt = (1 + a.moving * mw)[inner]
        l1 = ((out - tgt).abs()[inner] * wgt).mean()
        do, dc = out - blur(out, 1.4), tgt - blur(tgt, 1.4)
        detail = ((do - dc).abs()[inner] * wgt).mean()
        loss = l1 + a.detail * detail
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        sched.step()
        with torch.no_grad():
            base = None
            if step % 1000 == 0 or step in (100, 300):
                # The baseline on the same batch (the network's input, nothing added).
                x, ft0, ft1, prior = net.features(fa, fb, f01, f10, t)
                base = ((blend(fa, fb, ft0, ft1, prior, t) - tgt).abs()[inner] * wgt).mean().item()
        run = 0.98 * run + 0.02 * np.array([l1.item(), detail.item(), o.detach().abs().float().mean().item()])
        if base is not None:
            print(f"{step}: l1 {run[0]:.5f} (baseline on this batch {base:.5f}) detail {run[1]:.5f} "
                  f"out {run[2]:.4f} ({(time.time() - t0) / step * 1000:.0f} ms a step)", flush=True)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    torch.save({"state": net.state_dict(), "width": a.width, "dilations": dil, "args": vars(a)},
               os.path.join(ROOT, "out", f"{a.name}.pt"))
    print(f"saved {a.name}")


def load(name, dev="cpu"):
    ck = torch.load(os.path.join(ROOT, "out", f"{name}.pt"), map_location=dev)
    net = Net(ck["width"], ck["dilations"]).to(dev).eval()
    net.load_state_dict(ck["state"])
    return net


def interpolate(net, a, b, f01, f10, t):
    """For score.py: a, b (h, w, 3) float32 0..255; f01, f10 the hardware's (int16, grid
    2). The frame at t, (h, w, 3) float32 0..255."""
    dev = next(net.parameters()).device
    im = lambda x: torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].float().to(dev) / 255
    fl = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().to(dev) / 32
    with torch.no_grad():
        out, _ = net(im(a), im(b), fl(f01), fl(f10), torch.tensor([t], dtype=torch.float32, device=dev))
    return out[0].permute(1, 2, 0).cpu().numpy() * 255


def header(a):
    # As train_deblur.py's: each layer's B fragments for mma.sync's m16n8k8 (half floats,
    # two to a word); input channels padded to 16, output channels to 8; biases as floats.
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"), map_location="cpu")
    st = ck["state"]
    names = ["first"] + [f"mids.{i}" for i in range(len(ck["dilations"]))] + ["last"]
    lines = [f"// Generated by scripts/interp-train/train_interp.py --name {a.name} --header",
             "#pragma once",
             f"#define INTERP_WIDTH {ck['width']}",
             f"#define INTERP_DIL {{{', '.join(str(d) for d in ck['dilations'])}}}"]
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
        lines.append(f"__device__ const unsigned INTERP_W{li}[{len(frag)}] = {{{','.join(f'0x{v:08x}u' for v in frag)}}};")
        lines.append(f"__device__ const float INTERP_B{li}[{CO}] = {{{', '.join(f'{v:.8e}f' for v in bp)}}};")
    nm = len(ck["dilations"])
    lines.append(f"#define INTERP_MID_COUNT {nm}")
    lines.append("#define INTERP_MIDS(X) " + " ".join(f"X({i}, {d}, {i + 1})" for i, d in enumerate(ck["dilations"])))
    lines.append(f"#define INTERP_WLAST INTERP_W{nm + 1}")
    lines.append(f"#define INTERP_BLAST INTERP_B{nm + 1}")
    out = os.path.join(ROOT, "out", f"{a.name}.h")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--hw", help="the hardware's flow at grid 2 (sharpsight flow-test --pairs --grid 2)")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dilations", default="1,2,4,8,4,2,1")
    ap.add_argument("--moving", type=float, default=3.0, help="extra L1 weight at moving edges")
    ap.add_argument("--detail", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per-group", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only this many training groups (a quick try)")
    ap.add_argument("--leaky", type=float, default=0.1)
    ap.add_argument("--header", action="store_true")
    a = ap.parse_args()
    if a.header:
        header(a)
    else:
        if not a.hw:
            sys.exit("--hw FLOWS is wanted")
        train(a)
