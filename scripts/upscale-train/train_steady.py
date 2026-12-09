# Trains a steadier for upscaled video: from an upscaled frame and the two before it (any
# upscaler's, VSR's in the player), the frame with its detail held steady, where the
# upscaler's comes and goes from frame to frame (see docs/research.md: VSR's detail is less
# steady than plain scaling's). It's added to the upscaled frame.
#
# It's never trained on another upscaler's output: what it learns from is made here, a
# bicubic upscale plus the true detail at a strength that wanders from frame to frame and
# place to place, with some made-up detail that comes and goes, made afresh at each step.
# With --ours, it's also given our upscaler's output for the frame (train_upscale.py's, run
# on the same low-res frames), to choose between the two (a blend).
#
#   python train_steady.py --name s32 [--ours u48] [--steps 40000]
#   python train_steady.py --name s32 --apply DIR [DIR...]
#       (upscaled test runs, 1920x800 <first>.mp4 or .npy, to DIR-<name>/ for score.py)
#
# The network works at a quarter of the size (each 4x4 of samples, three frames, as 48
# channels), as the upscaler does at half the low-res size.
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import train_upscale as U  # noqa: E402

ROOT = U.ROOT
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "upscale-bench"))


class Steady(nn.Module):
    def __init__(self, width=32, dilations=(1, 2, 4, 8, 4, 2, 1), frames=3, ours=False):
        super().__init__()
        self.ours = ours
        cin = (frames + int(ours)) * 16
        self.first = nn.Conv2d(cin, width, 3, padding=1)
        self.mids = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in dilations)
        self.last = nn.Conv2d(width, 16, 3, padding=1)
        for c in [self.first, *self.mids]:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            nn.init.zeros_(c.bias)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, u, o=None):  # u: [N, 3, H, W] upscaled frames (the last is the one); o: ours, [N, 1, H, W]
        x = u if o is None else torch.cat([u, o], 1)
        x = F.pixel_unshuffle(x - 0.5, 4)
        x = F.relu(self.first(x))
        for c in self.mids:
            x = F.relu(c(x))
        return u[:, -1:] + F.pixel_shuffle(self.last(x), 4) / 8


def smooth_field(n, h, w, sigma, dev, gen):
    # Random smooth fields, [n, 1, h, w], about unit spread.
    f = torch.randn(n, 1, h // 8 + 2, w // 8 + 2, device=dev, generator=gen)
    f = U.blur(f, sigma / 8)
    f = f / f.flatten(1).std(1).clamp_min(1e-3).view(-1, 1, 1, 1)
    return F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False)


def flickery(low, clean, gen):
    # low: [N, 4, P, P], clean: [N, 4, 2P, 2P] -> an upscale of each frame whose detail
    # wanders: each run's detail at its own strength, varying over the picture and from
    # frame to frame, plus made-up fine detail, there in some frames and not others.
    N, T, h, w = clean.shape
    dev = clean.device
    base = F.interpolate(low.reshape(N * T, 1, *low.shape[2:]), scale_factor=2, mode="bicubic",
                         align_corners=False).view(N, T, h, w)
    detail = clean - base
    level = torch.empty(N, 1, 1, 1, device=dev).uniform_(0.6, 1.2, generator=gen)
    out = []
    for t in range(T):
        g = level + 0.3 * smooth_field(N, h, w, 24, dev, gen)
        noise = torch.randn(N, 1, h, w, device=dev, generator=gen)
        fake = noise - U.blur(noise, 0.8)
        amp = U.blur(detail[:, t:t + 1].abs(), 2) * 0.6
        on = (smooth_field(N, h, w, 16, dev, gen) > 0.5).float()
        out.append(base[:, t:t + 1] + g.clamp(0, 1.6) * detail[:, t:t + 1] + on * amp * fake)
    return torch.cat(out, 1).clamp(0, 1)


def losses(net, u, clean, ours, a):
    N = u.shape[0]
    inp = torch.cat([u[:, 0:3], u[:, 1:4]])
    o = net(inp, None if ours is None else torch.cat([ours[:, 0:1], ours[:, 1:2]]))[:, 0]
    c = torch.cat([clean[:, 2], clean[:, 3]])
    prev = torch.cat([clean[:, 1], clean[:, 2]])
    moving = (U.blur((c - prev).abs()[:, None], 2)[:, 0] > 4 / 255).float()
    wgt = 1 + a.moving * moving
    l1 = ((o - c).abs() * wgt).mean()
    do, dc = o[:, None] - U.blur(o[:, None], 1.4), c[:, None] - U.blur(c[:, None], 1.4)
    detail = ((do - dc).abs()[:, 0] * wgt).mean()
    o2, c2 = o.view(2, N, *o.shape[1:]), c.view(2, N, *c.shape[1:])
    temp = ((o2[1] - o2[0]) - (c2[1] - c2[0])).abs().mean()
    return l1 + a.detail * detail + a.temp * temp, (l1.item(), detail.item(), temp.item())


def load_ours(name, dev):
    ck = torch.load(os.path.join(ROOT, "out", f"{name}.pt"))
    net = U.make(ck)[0].to(dev).eval()
    net.load_state_dict(ck["state"])
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def train(a):
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    dev = "cuda"
    gen = torch.Generator(device=dev)
    gen.manual_seed(1)
    L, C = U.pool(a.sets.split(","), a.per_run, rng, 2)
    print(f"{len(L)} patches", flush=True)
    ours = load_ours(a.ours, dev) if a.ours else None
    net = Steady(a.width, ours=bool(a.ours)).to(dev)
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
        with torch.no_grad():
            u = flickery(lo, c, gen)
            o = None
            if ours is not None:
                o = torch.cat([ours(lo[:, 0:3]), ours(lo[:, 1:4])], 1)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = losses(net, u, c, o, a)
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
    torch.save({"state": net.state_dict(), "width": a.width, "ours": a.ours, "args": vars(a)},
               os.path.join(ROOT, "out", f"{a.name}.pt"))


def apply(a):
    from score import method_y  # upscaled runs read as score.py reads them
    dev = "cuda"
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"))
    net = Steady(ck["width"], ours=bool(ck["ours"])).to(dev).eval()
    net.load_state_dict(ck["state"])
    ours = load_ours(ck["ours"], dev) if ck["ours"] else None
    for d in a.apply:
        kind = "stream" if "stream" in os.path.basename(d.rstrip("\\/")) else "clean"
        out = f"{d.rstrip(chr(92) + '/')}-{a.name}"
        os.makedirs(out, exist_ok=True)
        for first, n, *_ in json.load(open(os.path.join(ROOT, "runs.json"))):
            up = torch.from_numpy(method_y(f"dir:{d}", kind, first).copy()).to(dev).float() / 255
            up = torch.cat([up[:1], up[:1], up])
            low = None
            if ours is not None:
                low = torch.from_numpy(U.luma(os.path.join(ROOT, kind, f"{first:05d}.mp4"), U.W // 2, U.H // 2)
                                       .copy()).to(dev).float() / 255
                low = torch.cat([low[:1], low[:1], low])
            res = []
            with torch.no_grad():
                for t in range(len(up) - 2):
                    o = ours(low[t:t + 3][None]) if ours is not None else None
                    r = net(up[t:t + 3][None], o)[0, 0]
                    res.append((r * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
            np.save(os.path.join(out, f"{first:05d}.npy"), np.stack(res))
        print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--ours", help="our upscaler's network (train_upscale.py --name), for a blend")
    ap.add_argument("--moving", type=float, default=2.0)
    ap.add_argument("--detail", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per-run", type=int, default=40)
    ap.add_argument("--sets", default="train,train-sintel,train-bbb")
    ap.add_argument("--apply", nargs="+", metavar="DIR")
    a = ap.parse_args()
    apply(a) if a.apply else train(a)
