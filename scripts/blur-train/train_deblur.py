# Trains the motion deblurring network: from three blurred frames in a row (the one to
# sharpen, and the ones either side, where what's smeared in one is often clearer), the
# middle one's luma sharper. With --causal, the frames are the one to sharpen and the two
# before it, so a player needn't wait for the next frame. It works at half size (each 2x2 of samples as four channels),
# so a few dilated layers see far enough (about 48 samples around) for long smears; the
# output's put back to full size and added to the frame.
#
#   python train_deblur.py --name d32 [--width 32] [--steps 30000]
#   python train_deblur.py --name d32 --apply   (the test runs, to ROOT/out-<name>/ for score.py)
#   python train_deblur.py --name d32 --header  (its weights for deblur.cu, ROOT/out/<name>.h)
#
# Losses: L1, more where it moves; L1 on the fine detail alone (so the detail that's put
# back is the right detail, not only as strong); and frame to frame change matching the
# clean frames' (so what's put back doesn't flicker).
import argparse, json, os, time, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upscale-train"))

ROOT = os.environ.get("BLUR_TRAIN_DIR", "blur-train-data")
W, H = 1920, 800
P = 128  # patch size, full size samples


class Net(nn.Module):
    def __init__(self, width=32, dilations=(1, 2, 4, 8, 4, 2, 1), frames=3, causal=False):
        super().__init__()
        self.frames = frames
        self.target = frames - 1 if causal else frames // 2
        ch = [4 * frames] + [width] * (len(dilations) + 1)
        self.first = nn.Conv2d(ch[0], width, 3, padding=1)
        self.mids = nn.ModuleList(nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in dilations)
        self.last = nn.Conv2d(width, 4, 3, padding=1)
        # Scaled for ReLU (PyTorch's default shrinks each layer's output, which nine deep
        # leaves nothing to learn from).
        for c in [self.first, *self.mids]:
            nn.init.kaiming_normal_(c.weight, nonlinearity="relu")
            nn.init.zeros_(c.bias)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)
        # Leaky ReLU's slope below zero, while training (--leaky): it eases to 0, a plain
        # ReLU (as the kernel runs), by halfway. Until then, units that go quiet still learn
        # and can come back.
        self.slope = 0.0

    def forward(self, y):  # y: [N, frames, H, W], 0..1; the middle frame's sharpened, [N, 1, H, W]
        x = F.pixel_unshuffle(y - 0.5, 2)
        x = F.leaky_relu(self.first(x), self.slope)
        for c in self.mids:
            x = F.leaky_relu(c(x), self.slope)
        mid = y[:, self.target:self.target + 1]
        return mid + F.pixel_shuffle(self.last(x), 2) / 8


def blur(x, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def align(y, target):
    # y: [N, 3, H, W] -> the other two frames lined up with frame `target` (flow.py's flow,
    # from ../upscale-train, which a player could run the same way).
    from flow import flow, warp
    cur = y[:, target:target + 1].float()
    out = [cur if i == target else warp(y[:, i:i + 1].float(), flow(y[:, i:i + 1].float(), cur)) for i in range(3)]
    return torch.cat(out, 1).to(y.dtype)


def runs(set_, test):
    rs = json.load(open(os.path.join(ROOT, set_, "runs.json")))["runs"]
    return [r for r in rs if bool(r[4]) == test]


def load(set_, first):
    d = np.load(os.path.join(ROOT, set_, f"{first:05d}.npz"))
    mask = np.unpackbits(d["mask"], axis=-1)[..., :W].astype(bool)
    return d["clean"], d["phone"], mask


def pool(set_, per_run, rng, kinds=None):
    # Patches of four frames in a row (two outputs, each from its three), mostly where it
    # moves; some anywhere, so still pictures are seen too. The clean frames and masks are
    # kept for all four (which two are outputs depends on --causal). With `kinds`, only
    # runs of those kinds (sets that say, as the noise set does).
    C, B, M = [], [], []
    for first, n, *_ in runs(set_, False):
        if kinds and str(np.load(os.path.join(ROOT, set_, f"{first:05d}.npz"))["kind"]) not in kinds:
            continue
        clean, blurred, mask = load(set_, first)
        for _ in range(per_run):
            t = int(rng.integers(0, len(clean) - 3))
            mv = np.argwhere(mask[t + 2][::8, ::8])
            if len(mv) and rng.random() < 0.8:
                cy, cx = mv[rng.integers(len(mv))] * 8
            else:
                cy, cx = rng.integers(0, H), rng.integers(0, W)
            y0 = int(np.clip(cy - P // 2, 0, H - P)) // 2 * 2
            x0 = int(np.clip(cx - P // 2, 0, W - P)) // 2 * 2
            C.append(clean[t:t + 4, y0:y0 + P, x0:x0 + P])
            B.append(blurred[t:t + 4, y0:y0 + P, x0:x0 + P])
            M.append(mask[t:t + 4, y0:y0 + P, x0:x0 + P])
    t = lambda a: torch.from_numpy(np.stack(a))
    return t(C), t(B), t(M)


def losses(net, clean, blurred, mask, a):
    # clean, blurred, mask: [N, 4, P, P] (frames t to t + 3); the outputs are frames
    # t + 1 and t + 2 (or with --causal, t + 2 and t + 3), each from its three.
    N = clean.shape[0]
    inp = torch.cat([blurred[:, 0:3], blurred[:, 1:4]])
    if a.align:
        inp = align(inp, net.target)
    o = net(inp)[:, 0]  # [2N, P, P]
    k = net.target
    c = torch.cat([clean[:, k], clean[:, k + 1]])
    m = torch.cat([mask[:, k], mask[:, k + 1]])
    wgt = 1 + a.moving * m
    l1 = ((o - c).abs() * wgt).mean()
    do, dc = o[:, None] - blur(o[:, None], 1.4), c[:, None] - blur(c[:, None], 1.4)
    detail = ((do - dc).abs()[:, 0] * wgt).mean()
    o2, c2 = o.view(2, N, P, P), c.view(2, N, P, P)
    temp = ((o2[1] - o2[0]) - (c2[1] - c2[0])).abs().mean()
    return l1 + a.detail * detail + a.temp * temp, (l1.item(), detail.item(), temp.item())


def train(a):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    dev = "cuda"
    t0 = time.time()
    C, B, M = pool(a.set, a.per_run, rng, a.kinds.split(",") if a.kinds else None)
    print(f"{len(C)} patches in {time.time() - t0:.0f} s", flush=True)
    dil = tuple(int(d) for d in a.dilations.split(","))
    net = Net(a.width, dil, causal=a.causal).to(dev)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(ROOT, "out", f"{a.init}.pt"))["state"])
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
        net.slope = a.leaky * max(0.0, 1 - step / (a.steps / 2))
        idx = torch.from_numpy(rng.integers(0, len(C), a.batch))
        c = C[idx].to(dev).float() / 255
        b = B[idx].to(dev).float() / 255
        m = M[idx].to(dev).float()
        # Flips, and turns by a right angle: motion any way.
        if rng.random() < 0.5:
            c, b, m = c.flip(-1), b.flip(-1), m.flip(-1)
        if rng.random() < 0.5:
            c, b, m = c.flip(-2), b.flip(-2), m.flip(-2)
        if rng.random() < 0.5:
            c, b, m = c.transpose(-1, -2), b.transpose(-1, -2), m.transpose(-1, -2)
        with torch.autocast("cuda", torch.bfloat16):
            loss, parts = losses(net, c, b, m, a)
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
    torch.save({"state": net.state_dict(), "width": a.width, "dilations": dil, "causal": a.causal, "align": a.align,
                "args": vars(a)},
               os.path.join(ROOT, "out", f"{a.name}.pt"))


def apply(a):
    dev = "cuda"
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"))
    net = Net(ck["width"], ck["dilations"], causal=ck.get("causal", False)).to(dev).eval()
    net.load_state_dict(ck["state"])
    out = os.path.join(ROOT, f"out-{a.name}")
    os.makedirs(out, exist_ok=True)
    for first, n, *_ in runs(a.set, True):
        _, blurred, _ = load(a.set, first)
        b = torch.from_numpy(blurred).to(dev).float() / 255
        # The ends: their own frame for the ones missing (as a player does after a seek).
        b = torch.cat([b[:1], b[:1], b]) if net.target == 2 else torch.cat([b[:1], b, b[-1:]])
        res = []
        with torch.no_grad():
            for t in range(len(blurred)):
                x = b[t:t + 3][None]
                o = net(align(x, net.target) if ck.get("align") else x)[0, 0]
                res.append((o * 255 + 0.5).clamp(0, 255).byte().cpu().numpy())
        np.save(os.path.join(out, f"{first:05d}.npy"), np.stack(res))
    print(f"wrote {out}")


def header(a):
    # The weights for deblur.cu, as each layer's B fragments for mma.sync's m16n8k8 (half
    # floats, two to a word): for tap k (row-major, 3x3), 8 input channels ks, 8 output
    # channels nt and lane l (g = l / 4, t = l % 4), output channel nt*8 + g and input
    # channels ks*8 + t*2 and + 1. Input channels are padded to a multiple of 16 and output
    # channels to 8, with zeros; biases as floats, padded too.
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"), map_location="cpu")
    st = ck["state"]
    names = ["first"] + [f"mids.{i}" for i in range(len(ck["dilations"]))] + ["last"]
    lines = [f"// Generated by scripts/blur-train/train_deblur.py --name {a.name} --header",
             "#pragma once",
             f"#define DEBLUR_WIDTH {ck['width']}",
             f"#define DEBLUR_DIL {{{', '.join(str(d) for d in ck['dilations'])}}}",
             f"#define DEBLUR_CAUSAL {int(ck.get('causal', False))}"]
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
        body = ",".join(f"0x{v:08x}u" for v in frag)
        lines.append(f"__device__ const unsigned DEBLUR_W{li}[{len(frag)}] = {{{body}}};")
        lines.append(f"__device__ const float DEBLUR_B{li}[{CO}] = {{{', '.join(f'{v:.8e}f' for v in bp)}}};")
    nm = len(ck["dilations"])
    lines.append(f"#define DEBLUR_MID_COUNT {nm}")
    lines.append("#define DEBLUR_MIDS(X) " + " ".join(f"X({i}, {d}, {i + 1})" for i, d in enumerate(ck["dilations"])))
    lines.append(f"#define DEBLUR_WLAST DEBLUR_W{nm + 1}")
    lines.append(f"#define DEBLUR_BLAST DEBLUR_B{nm + 1}")
    out = os.path.join(ROOT, "out", f"{a.name}.h")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", default="blur")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dilations", default="1,2,4,8,4,2,1")
    ap.add_argument("--moving", type=float, default=2.0, help="extra L1 weight where it moves")
    ap.add_argument("--detail", type=float, default=1.0)
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--per-run", type=int, default=300)
    ap.add_argument("--init")
    ap.add_argument("--kinds", help="only training runs of these kinds, comma separated (the noise set: none, sensor, grain)")
    ap.add_argument("--leaky", type=float, default=0.0,
                    help="leaky ReLU's slope at first, easing to a plain ReLU by halfway (units that die can come back)")
    ap.add_argument("--causal", action="store_true", help="the frame and the two before it, not one either side")
    ap.add_argument("--align", action="store_true", help="the other frames lined up with the one fixed (flow.py)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--header", action="store_true", help="the weights for kernels/deblur.cu")
    a = ap.parse_args()
    header(a) if a.header else apply(a) if a.apply else train(a)
