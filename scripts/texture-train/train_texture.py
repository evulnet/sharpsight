# Trains Sharpsight's skin texture network: a small convolutional network on the luma that
# adds back the fine texture a phone's noise reduction took off skin. Its input is only the
# picture (no noise), so the texture it adds follows what it's on: the same skin, moved,
# gets the same texture, and it doesn't crawl.
#
# Trained on ROOT/<set>/*.npz (degrade.py) from find_shots.py's training runs, on pairs of
# frames in a row:
# - L1 against the clean frame, everywhere (it mustn't change what's there);
# - on skin, the strength of the detail in two fine bands, as the clean frame's (in 8x8
#   areas, in logs): this is what pulls against the waxy look, where L1 alone gives up;
# - on skin, the change from one frame to the next as the clean frames' (no flicker).
#
#   python train_texture.py --name t16 [--width 16] [--layers 5] [--tex 0.1] [--temp 0.5] [--dirs]
#   python train_texture.py --name t16 --apply   (the test runs, to ROOT/out-<name>/ for score.py)
#   python train_texture.py --name t16 --header  (its weights for skin.cu, ROOT/out/<name>.h)
#
# With --adv, a discriminator (used only in training) also learns to tell the clean skin's
# fine detail from the network's, and the network to make detail it can't tell: matching
# strengths alone gives an even grain, where skin's is pores and lines. --init starts from
# a trained network.
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.environ.get("TEXTURE_TRAIN_DIR", "texture-train-data")
dev = "cuda"
W, H = 1920, 800
P = 128  # patch side


class Net(nn.Module):
    # 3x3 convolutions (each spread out by its dilation, for a wider view at the same
    # cost), ReLU between; the output is added to the input.
    def __init__(self, width, layers, dilations=None):
        super().__init__()
        ch = [1] + [width] * (layers - 1) + [1]
        dl = dilations or [1] * layers
        assert len(dl) == layers, "one dilation a layer"
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=d, dilation=d) for a, b, d in zip(ch[:-1], ch[1:], dl))
        nn.init.zeros_(self.convs[-1].weight)
        nn.init.zeros_(self.convs[-1].bias)

    def forward(self, y):  # y: [N, 1, H, W], 0..1
        x = y - 0.5
        for i, c in enumerate(self.convs):
            x = c(x)
            if i < len(self.convs) - 1:
                x = F.relu(x)
        return y + x / 16  # small corrections, learnt at a comfortable scale


class Critic(nn.Module):
    # Sees a patch's fine detail (above about 3 samples across); one score per 8x8 area.
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 64, 4, 2, 1), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, 3, 1, 1))

    def forward(self, y):
        return self.net((y - blur(y, 2.8)) * 16)


def blur(x, s):
    r = int(3 * s + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * s * s))
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def bands(x):
    g1, g2, g3 = blur(x, 0.7), blur(x, 1.4), blur(x, 2.8)
    return x - g1, g1 - g2, g2 - g3


def directions(b, dirs):
    # The band itself, or its differences across, down and along the two diagonals (the
    # same size, the last row and column repeated).
    if not dirs:
        return [b]
    p = F.pad(b, (0, 1, 0, 1), mode="replicate")
    c = p[..., :-1, :-1]
    return [p[..., :-1, 1:] - c, p[..., 1:, :-1] - c, p[..., 1:, 1:] - c, p[..., 1:, :-1] - p[..., :-1, 1:]]


def runs(set_, test):
    rs = json.load(open(os.path.join(ROOT, set_, "runs.json")))["runs"]
    return [r for r in rs if bool(r[4]) == test]


def load(set_, first):
    d = np.load(os.path.join(ROOT, set_, f"{first:05d}.npz"))
    mask = np.unpackbits(d["mask"], axis=-1)[..., :W]
    return d["clean"], d["phone"], mask


def pool(set_, per_run, rng):
    # Patches of pairs of frames in a row: most centred on skin, the rest anywhere.
    C, Pn, M = [], [], []
    for first, n, *_ in runs(set_, False):
        clean, phone, mask = load(set_, first)
        for _ in range(per_run):
            t = int(rng.integers(0, len(clean) - 1))
            if np.abs(clean[t].astype(np.int16) - clean[t + 1]).mean() >= 12:
                continue  # a cut
            sk = np.argwhere(mask[t][::4, ::4])
            if len(sk) and rng.random() < 0.75:
                cy, cx = sk[rng.integers(len(sk))] * 4
            else:
                cy, cx = rng.integers(0, H), rng.integers(0, W)
            y0, x0 = int(np.clip(cy - P // 2, 0, H - P)), int(np.clip(cx - P // 2, 0, W - P))
            C.append(clean[t:t + 2, y0:y0 + P, x0:x0 + P])
            Pn.append(phone[t:t + 2, y0:y0 + P, x0:x0 + P])
            M.append(mask[t:t + 2, y0:y0 + P, x0:x0 + P])
    t = lambda a: torch.from_numpy(np.stack(a))
    return t(C), t(Pn), t(M)


def losses(net, clean, phone, mask, a):
    # Each [N, 2, P, P]: frames t and t + 1.
    N = clean.shape[0]
    c = clean.reshape(2 * N, 1, P, P)
    p = phone.reshape(2 * N, 1, P, P)
    m = mask.reshape(2 * N, 1, P, P)
    o = net(p)
    l1 = (o - c).abs().mean()
    # Detail strength in 8x8 areas, fine and next band, on skin: with --dirs, each band's
    # changes across, down and along both diagonals apart, so detail lined up one way (as
    # an encoder's blocks leave it) doesn't stand in for skin's, which has no direction.
    tex = 0.0
    msk = F.avg_pool2d(m, 8)
    for bo, bc in list(zip(bands(o), bands(c)))[:2]:
        for fo, fc in zip(directions(bo, a.dirs), directions(bc, a.dirs)):
            eo = F.avg_pool2d(fo * fo, 8)
            ec = F.avg_pool2d(fc * fc, 8)
            tex = tex + ((torch.log(eo + 1e-6) - torch.log(ec + 1e-6)).abs() * msk).sum() / (msk.sum() + 1)
    # Frame to frame, as the clean frames change.
    o2, c2, m2 = o.view(N, 2, P, P), c.view(N, 2, P, P), m.view(N, 2, P, P)
    both = m2[:, 0] * m2[:, 1]
    temp = (((o2[:, 1] - o2[:, 0]) - (c2[:, 1] - c2[:, 0])).abs() * both).sum() / (both.sum() + 1)
    return l1 + a.tex * tex + a.temp * temp, (l1.item(), float(tex), temp.item()), (o, c, m)


def train(a):
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    t0 = time.time()
    C, Pn, M = pool(a.set, a.per_run, rng)
    print(f"{len(C)} patch pairs in {time.time() - t0:.0f} s", flush=True)
    C, Pn, M = C.to(dev), Pn.to(dev), M.to(dev)
    dl = [int(x) for x in a.dilations.split(",")] if a.dilations else None
    net = Net(a.width, a.layers, dl).to(dev)
    view = 1 + 2 * sum(dl or [1] * a.layers)
    print(f"{sum(p.numel() for p in net.parameters())} weights, a {view}x{view} view", flush=True)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(ROOT, "out", f"{a.init}.pt"))["state"])
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.5, 0.9) if a.adv else (0.9, 0.999))
    critic = Critic().to(dev) if a.adv else None
    copt = torch.optim.Adam(critic.parameters(), lr=a.lr, betas=(0.5, 0.9)) if a.adv else None
    adv = 0.0
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    for step in range(1, a.steps + 1):
        i = torch.randint(0, len(C), (a.batch,), device=dev)
        c, p, m = C[i].float() / 255, Pn[i].float() / 255, M[i].float()
        if torch.rand(()) < 0.5:
            c, p, m = c.flip(-1), p.flip(-1), m.flip(-1)
        loss, parts, (o, cl, mk) = losses(net, c, p, m, a)
        if critic is not None:
            # Scored where there's skin (most of an 8x8 area).
            w = (F.avg_pool2d(mk, 8) > 0.5).float()
            if w.sum() > 0:
                real, fake = critic(cl), critic(o.detach())
                closs = ((F.relu(1 - real) + F.relu(1 + fake)) * w).sum() / w.sum()
                copt.zero_grad()
                closs.backward()
                copt.step()
                g = -(critic(o) * w).sum() / w.sum()
                loss = loss + a.adv * g
                adv = g.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step}: loss {loss.item():.5f} (L1 {parts[0]:.5f}, texture {parts[1]:.4f}, "
                  f"flicker {parts[2]:.5f}, critic {adv:.3f}) {time.time() - t0:.0f} s", flush=True)
    os.makedirs(os.path.join(ROOT, "out"), exist_ok=True)
    torch.save({"state": net.state_dict(), "width": a.width, "layers": a.layers, "dilations": dl, "args": vars(a)},
               os.path.join(ROOT, "out", f"{a.name}.pt"))


@torch.no_grad()
def apply(a):
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"))
    net = Net(ck["width"], ck["layers"], ck.get("dilations")).to(dev)
    net.load_state_dict(ck["state"])
    out = os.path.join(ROOT, f"out-{a.name}")
    os.makedirs(out, exist_ok=True)
    for first, n, *_ in runs(a.set, True):
        _, phone, _ = load(a.set, first)
        ys = []
        for f in phone:
            y = torch.from_numpy(f).to(dev).float()[None, None] / 255
            ys.append((net(y)[0, 0].clamp(0, 1) * 255 + 0.5).byte().cpu().numpy())
        np.save(os.path.join(out, f"{first:05d}.npy"), np.stack(ys))
    print(f"wrote {out}")


def header(a):
    # The network's weights as kernels/skin_nn.h, for crates/ss-cuda/kernels/skin.cu: each
    # layer's [out][in][3][3] weights, then its biases.
    ck = torch.load(os.path.join(ROOT, "out", f"{a.name}.pt"))
    st, dl = ck["state"], ck.get("dilations") or [1] * ck["layers"]
    assert ck["width"] == 16 and len(dl) == 5, "skin.cu is written for 5 layers 16 wide"
    fmt = lambda t: ",".join(f"{v:.8g}f" for v in t.flatten().tolist())
    lines = [f"// Generated by scripts/texture-train/train_texture.py --header ({a.name}). The skin",
             "// texture network: five 3x3 convolutions (1 -> 16 -> 16 -> 16 -> 16 -> 1), ReLU between,",
             "// dilated by SKIN_DIL; the output, divided by 16, is added to the luma (0 to 1, less 0.5",
             "// for the first layer's input).",
             f"#define SKIN_DIL {{{', '.join(str(d) for d in dl)}}}"]
    for i in range(5):
        # The middle layers' are read by each thread for its own share (not all one value at
        # once, as constant memory wants).
        mem = "__device__ const" if 0 < i < 4 else "__constant__"
        lines.append(f"{mem} float SKIN_W{i}[] = {{{fmt(st[f'convs.{i}.weight'])}}};")
        lines.append(f"__constant__ float SKIN_B{i}[] = {{{fmt(st[f'convs.{i}.bias'])}}};")
    out = os.path.join(ROOT, "out", f"{a.name}.h")
    open(out, "w").write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--set", default="phone")
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--dilations", default="", help="one a layer, as 1,2,4,2,1")
    ap.add_argument("--tex", type=float, default=0.1)
    ap.add_argument("--temp", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--per-run", type=int, default=200)
    ap.add_argument("--dirs", action="store_true", help="texture loss by direction")
    ap.add_argument("--adv", type=float, default=0.0, help="weight of the critic's score")
    ap.add_argument("--init", default="", help="start from this trained network")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--header", action="store_true", help="write the weights for skin.cu")
    a = ap.parse_args()
    header(a) if a.header else apply(a) if a.apply else train(a)
