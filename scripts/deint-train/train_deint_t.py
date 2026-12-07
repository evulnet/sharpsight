# Train Sharpsight's temporal deinterlacing network: the missing pixel from the field's own
# rows around it and from the fields either side in time (moved along the deinterlacer's
# block motion, as found by a port of its `mc_search`, and unmoved). Progressive frames in
# runs; each frame stands for one field's moment, so a field is every other row of one.
import argparse, math, os, subprocess, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# FFmpeg and FFprobe from the PATH unless named; the films in ROOT/src, caches in ROOT/frames,
# models (.pt) and the generated CUDA headers (.h) in ROOT/out.
FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE", "ffprobe")
ROOT = os.environ.get("DEINT_TRAIN_DIR", "deint-train-data")
dev = "cuda"
SR, SC = 6, 17  # the field's own window
TR, TC = 3, 7   # moved along the motion, either side (columns in whole samples)
ZR, ZC = 3, 3   # unmoved, either side
QR, QC = 2, 5   # the fields two either side (this field's rows), moved twice as far
D = SR * SC + 2 * TR * TC + 2 * ZR * ZC + 2 * QR * QC


def extract_runs(src, every, run, name):
    out = os.path.join(ROOT, "frames", f"{name}-runs{run}.npy")
    if os.path.exists(out):
        return np.load(out)
    wh = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height", "-of", "csv=p=0", src],
                        capture_output=True, text=True).stdout.strip().split(",")
    w, h = int(wh[0]), int(wh[1])
    vf = f"select='lt(mod(n,{every}),{run})',extractplanes=y"
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", src, "-an", "-sn", "-vf", vf, "-fps_mode", "passthrough",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    fr = fr[: len(fr) // run * run].reshape(-1, run, h, w)
    keep = [i for i in range(len(fr)) if fr[i, run // 2].std() > 8]
    fr = np.ascontiguousarray(fr[keep])
    np.save(out, fr)
    print(f"{name}: {len(fr)} runs of {run}, {w}x{h}", flush=True)
    return fr


def mc_search(a, b, miss):
    # The kernel's search, for the field of rows `miss` missing: a (before) and b (after) are
    # whole frames [H, W] (only rows `miss` read). Vectors [BH, BW, 2]: dx half samples, dy rows.
    H, W = a.shape
    am, bm = a[miss::2].float(), b[miss::2].float()
    Hm = am.shape[0]

    def halves(f):
        nxt = torch.cat([f[:, 1:], f[:, -1:]], 1)
        h2 = torch.stack([f, 0.5 * (f + nxt)], 2).reshape(f.shape[0], 2 * W)
        # Room either side for the search (clamped as the kernel's window is).
        return F.pad(h2[None, None], (64, 64, 0, 0), mode="replicate")[0, 0], 64

    ah, pa = halves(am)
    bh, pb = halves(bm)
    BH, BW = (H + 15) // 16, (W + 15) // 16
    best = torch.full((BH, BW), 1 << 30, device=dev, dtype=torch.int64)
    which = torch.zeros((BH, BW), device=dev, dtype=torch.int64)
    rows = torch.arange(Hm, device=dev)
    cols2 = 2 * torch.arange(W, device=dev)
    # Rows of each block: the field rows by/2 .. by/2+7 (8 of them), where they exist; a block
    # row's field rows start at 8 * block row.
    for c in range(512):
        dx, dyf = (c & 63) - 32, (c >> 6) - 4
        ra = (rows - dyf).clamp(0, Hm - 1)
        rb = (rows + dyf).clamp(0, Hm - 1)
        va = ah[ra][:, cols2 - dx + pa]
        vb = bh[rb][:, cols2 + dx + pb]
        d = (va - vb).abs()
        # Pad to whole blocks with zeros (the kernel counts only rows and columns there are).
        d = F.pad(d, (0, BW * 16 - W, 0, BH * 8 - Hm))
        sad = d.reshape(BH, 8, BW, 16).sum((1, 3))
        cost = sad.long() + (abs(dx) * 3 + abs(2 * dyf) * 6)
        better = cost < best
        best = torch.where(better, cost, best)
        which = torch.where(better, torch.full_like(which, c), which)
    return torch.stack([(which & 63) - 32, 2 * ((which >> 6) - 4)], 2).to(torch.int8)


def gratings(bg, n, L=5, H=544, W=960, seed=11):
    # Moving gratings (fences, blinds, stripes: repeating patterns, where block motion finds
    # wrong matches) in a rectangle over a still film frame: n runs of L frames, [n, L, H, W].
    g = torch.Generator(device=dev).manual_seed(seed)
    r = lambda *shape: torch.rand(*shape, device=dev, generator=g)
    out = torch.empty((n, L, H, W), dtype=torch.uint8, device=dev)
    ss = 4
    yy, xx = torch.meshgrid(torch.arange(H * ss, device=dev) / ss, torch.arange(W * ss, device=dev) / ss, indexing="ij")
    for i in range(n):
        th = r(1) * math.pi
        period = 3.0 + r(1) * 21.0
        speed = r(1) * 6.0 * (1 if r(1) < 0.5 else -1)
        square = r(1) < 0.5
        lo, hi = sorted((r(2) * 255).tolist())
        if hi - lo < 40:
            hi = min(255.0, lo + 40.0)
        u = xx * torch.cos(th) + yy * torch.sin(th)
        fb = bg[int(r(1) * len(bg))]
        fy, fx = int(r(1) * (fb.shape[0] - H)), int(r(1) * (fb.shape[1] - W))
        back = fb[fy:fy + H, fx:fx + W].float()
        x0, x1 = sorted((r(2) * W).long().tolist())
        y0, y1 = sorted((r(2) * H).long().tolist())
        if r(1) < 0.4 or x1 - x0 < 64 or y1 - y0 < 64:
            x0, y0, x1, y1 = 0, 0, W, H
        for k in range(L):
            ph = 2 * math.pi * (u - speed * k) / period
            wave = torch.sin(ph)
            if square:
                wave = torch.tanh(4.0 * wave)
            img = F.avg_pool2d(((wave + 1) * 0.5 * (hi - lo) + lo)[None, None], ss)[0, 0]
            fr = back.clone()
            fr[y0:y1, x0:x1] = img[y0:y1, x0:x1]
            fr = fr + torch.randn(fr.shape, device=dev, generator=g) * 1.5
            out[i, k] = fr.round().clamp(0, 255).byte()
    return out


def keep_in(r, H):
    # Nearest row of r's parity inside.
    r = torch.where(r < 0, r % 2, r)
    return torch.where(r >= H, H - 2 + (r - H) % 2, r)


class Set:
    # One source's runs [N, L, H, W] on the GPU, with each sample's (run, centre, stride,
    # missing parity) and its motion.
    def __init__(s, runs, strides, cache=None):
        s.fr = runs
        N, L, H, W = runs.shape
        s.flat = runs.view(N * L, H, W)
        s.H, s.W, s.L = H, W, L
        ents, vecs = [], []
        t0 = time.time()
        path = cache and os.path.join(ROOT, "frames", cache + "-motion.npy")
        have = torch.from_numpy(np.load(path)).to(dev) if path and os.path.exists(path) else None
        for n in range(N):
            for st in strides:
                c = L // 2
                if c - 2 * st < 0 or c + 2 * st >= L:
                    continue
                for miss in (0, 1):
                    ents.append((n, c, st, miss))
                    if have is None:
                        vecs.append(mc_search(runs[n, c - st], runs[n, c + st], miss))
        s.ents = torch.tensor(ents, device=dev)
        s.vecs = have if have is not None else torch.stack(vecs)
        if path and have is None:
            np.save(path, s.vecs.cpu().numpy())
        print(f"  {len(ents)} samples' motion in {time.time() - t0:.0f} s", flush=True)

    def pixels(s, m):
        e = torch.randint(0, len(s.ents), (m,), device=dev)
        n, c, st, miss = s.ents[e].unbind(1)
        y = 2 * torch.randint(0, s.H // 2, (m,), device=dev) + miss
        y = torch.where(y >= s.H, y - 2, y)
        x = torch.randint(0, s.W, (m,), device=dev)
        v = s.vecs[e, y >> 4, x >> 4].long()
        return n, c, st, y, x, v[:, 0], v[:, 1]


def at(s, frame, rows, cols):
    return s.flat[frame, rows, cols.clamp(0, s.W - 1)].float()


def half_at(s, frame, rows, h2):
    x = h2 >> 1
    even = at(s, frame, rows, x)
    odd = (20 * (at(s, frame, rows, x) + at(s, frame, rows, x + 1)) - 5 * (at(s, frame, rows, x - 1) + at(s, frame, rows, x + 2))
           + at(s, frame, rows, x - 2) + at(s, frame, rows, x + 3)) / 32
    return torch.where((h2 & 1) == 1, odd, even)


def inputs(s, m):
    n, c, st, y, x, dx, dy = s.pixels(m)
    L, H = s.L, s.H
    cur, prv, nxt = n * L + c, n * L + c - st, n * L + c + st
    srows = keep_in(y[:, None] + torch.arange(-SR + 1, SR, 2, device=dev)[None], H)
    scols = x[:, None] + torch.arange(-(SC // 2), SC // 2 + 1, device=dev)[None]
    sp = at(s, cur[:, None, None], srows[:, :, None], scols[:, None, :]).flatten(1)
    tr = torch.arange(-(TR // 2), TR // 2 + 1, device=dev)[None] * 2
    tc = torch.arange(-(TC // 2), TC // 2 + 1, device=dev)[None] * 2
    rp = keep_in(y[:, None] - dy[:, None] + tr, H)
    rn = keep_in(y[:, None] + dy[:, None] + tr, H)
    hp = 2 * x[:, None] - dx[:, None] + tc
    hn = 2 * x[:, None] + dx[:, None] + tc
    tp = half_at(s, prv[:, None, None], rp[:, :, None], hp[:, None, :]).flatten(1)
    tn = half_at(s, nxt[:, None, None], rn[:, :, None], hn[:, None, :]).flatten(1)
    zr = keep_in(y[:, None] + torch.arange(-(ZR // 2), ZR // 2 + 1, device=dev)[None] * 2, H)
    zc = x[:, None] + torch.arange(-(ZC // 2), ZC // 2 + 1, device=dev)[None]
    zp = at(s, prv[:, None, None], zr[:, :, None], zc[:, None, :]).flatten(1)
    zn = at(s, nxt[:, None, None], zr[:, :, None], zc[:, None, :]).flatten(1)
    # Two fields either side: this field's rows, moved twice as far (dx in whole samples).
    qr = torch.tensor([-1, 1], device=dev)[None]
    qc = torch.arange(-(QC // 2), QC // 2 + 1, device=dev)[None]
    rq_p = keep_in(y[:, None] - 2 * dy[:, None] + qr, H)
    rq_n = keep_in(y[:, None] + 2 * dy[:, None] + qr, H)
    qp = at(s, (cur - 2 * st)[:, None, None], rq_p[:, :, None], (x[:, None] - dx[:, None] + qc)[:, None, :]).flatten(1)
    qn = at(s, (cur + 2 * st)[:, None, None], rq_n[:, :, None], (x[:, None] + dx[:, None] + qc)[:, None, :]).flatten(1)
    tgt = at(s, cur, y, x)
    return torch.cat([sp, tp, tn, zp, zn, qp, qn], 1), tgt


def cubic(win):
    m = SC // 2
    r = lambda k: win[:, k * SC + m]
    return (5077.0 * (r(2) + r(3)) - 981.0 * (r(1) + r(4))) / 8192.0


def mc_avg(win):
    o = SR * SC
    mid = (TR // 2) * TC + TC // 2
    return 0.5 * (win[:, o + mid] + win[:, o + TR * TC + mid])


def batch(sets, weights, n, hard):
    k = torch.multinomial(weights, n * (4 if hard else 1), replacement=True)
    ins, tgts = [], []
    for i, s in enumerate(sets):
        m = int((k == i).sum())
        if m:
            a, t = inputs(s, m)
            ins.append(a)
            tgts.append(t)
    x, t = torch.cat(ins), torch.cat(tgts)
    if hard:
        err = (t - cubic(x)).abs() + (t - mc_avg(x)).abs()
        pick = torch.multinomial(err + 1.0, n, replacement=False)
        x, t = x[pick], t[pick]
    return x, t


class Net(nn.Module):
    def __init__(s, H, K):
        super().__init__()
        s.g1, s.g2, s.pred = nn.Linear(D, H), nn.Linear(H, K), nn.Linear(D, K)

    def forward(s, x):
        sp = x[:, : SR * SC]
        m = sp.mean(1, keepdim=True)
        sd = (sp.var(1, unbiased=False, keepdim=True) + 1.0).sqrt()
        z = (x - m) / sd
        g = torch.softmax(s.g2(F.relu(s.g1(z))), 1)
        return m[:, 0] + sd[:, 0] * (g * s.pred(z)).sum(1)


def augment(x, t):
    n = len(x)
    inv = torch.rand(n, device=dev) < 0.5
    x = torch.where(inv[:, None], 255.0 - x, x)
    t = torch.where(inv, 255.0 - t, t)
    x = x + torch.randn_like(x) * (torch.rand(n, 1, device=dev) * 2.0)
    return x, t


def psnr(mse):
    return 10 * math.log10(255.0 ** 2 / max(mse, 1e-9))


def export(net, a, path):
    sd = {k: v.detach().float().cpu().numpy() for k, v in net.state_dict().items()}
    lines = ["// Generated by train_deint_t.py: the temporal deinterlacing network's weights.",
             f"#define NNT_SROWS {SR}", f"#define NNT_SCOLS {SC}", f"#define NNT_TROWS {TR}", f"#define NNT_TCOLS {TC}",
             f"#define NNT_ZROWS {ZR}", f"#define NNT_ZCOLS {ZC}", f"#define NNT_QROWS {QR}", f"#define NNT_QCOLS {QC}",
             f"#define NNT_INPUTS {D}",
             f"#define NNT_HIDDEN {a.hidden}", f"#define NNT_EXPERTS {a.experts}"]
    for k, v in sd.items():
        v = v.T if v.ndim == 2 else v
        flat = ", ".join(f"{x:.8e}f" for x in v.reshape(-1))
        lines.append(f"__constant__ float nnt_{k.replace('.', '_')}[{v.size}] = {{{flat}}};")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--name", default="t")
    ap.add_argument("--spatial", default="moe6x17", help="the spatial model to compare with")
    ap.add_argument("--init", default="", help="a model to start from")
    ap.add_argument("--synth", type=int, default=0, help="runs of moving gratings to add")
    ap.add_argument("--synth-share", type=float, default=0.15)
    a = ap.parse_args()
    torch.manual_seed(1)
    src = os.path.join(ROOT, "src")
    movies = [("Sintel.2010.1080p.mkv", 72, 5, "sintel", [1]), ("tears_of_steel_1080p.mov", 72, 5, "tos", [1]),
              ("bbb_sunflower_1080p_60fps_normal.mp4", 180, 5, "bbb", [1])]
    train, val = [], []
    for f, every, run, name, strides in movies:
        fr = extract_runs(os.path.join(src, f), every, run, name)
        # Every tenth run held out (not the end: that's the credits).
        idx = np.arange(len(fr))
        t = torch.from_numpy(fr[idx % 10 != 5]).to(dev)
        print(f"{name}: train", flush=True)
        train.append(Set(t, strides, name + "-q-train10"))
        print(f"{name}: half", flush=True)
        N, L, H, W = t.shape
        flat = t.view(N * L, 1, H, W)
        half = torch.cat([F.interpolate(flat[i:i + 32].float(), scale_factor=0.5, mode="area").round().clamp(0, 255).byte()
                          for i in range(0, N * L, 32)])
        train.append(Set(half.view(N, L, H // 2, W // 2), strides, name + "-q-half10"))
        print(f"{name}: val", flush=True)
        val.append(Set(torch.from_numpy(fr[idx % 10 == 5]).to(dev), strides, name + "-q-val10"))
    weights = torch.tensor([float(s.H * s.W * len(s.ents)) for s in train], device=dev)
    if a.synth:
        bg = train[0].fr[:, 2]
        print("gratings", flush=True)
        gt = Set(gratings(bg, a.synth), [1], f"gratings{a.synth}-train")
        gv = Set(gratings(bg, max(a.synth // 10, 8), seed=99), [1], f"gratings{a.synth}-val")
        train.append(gt)
        weights = torch.cat([weights, (weights.sum() * a.synth_share / (1 - a.synth_share)).reshape(1)])
        torch.manual_seed(5)
        gval = {"gratings": batch([gv], torch.ones(1, device=dev), 1 << 17, False)}
    else:
        gval = {}
    vweights = torch.tensor([float(s.H * s.W * len(s.ents)) for s in val], device=dev)
    torch.manual_seed(7)
    vsets = {"all": batch(val, vweights, 1 << 18, False), "hard": batch(val, vweights, 1 << 18, True), **gval}
    # The spatial model, on the same pixels (its window's the first part of these).
    import train_deint as sp_mod
    spat = sp_mod.Net(6, 17, "moe", 32, 16).to(dev)
    spat.load_state_dict(torch.load(os.path.join(ROOT, "out", a.spatial + ".pt")))
    spat.eval()
    torch.manual_seed(1)
    net = Net(a.hidden, a.experts).to(dev)
    if a.init:
        net.load_state_dict(torch.load(os.path.join(ROOT, "out", a.init + ".pt")))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)

    def evaluate():
        net.eval()
        out = {}
        with torch.no_grad():
            for k, (x, t) in vsets.items():
                def mse(f):
                    return sum(F.mse_loss(f(x[i:i + 65536]), t[i:i + 65536], reduction="sum").item()
                               for i in range(0, len(x), 65536)) / len(x)
                out[k] = (psnr(F.mse_loss(cubic(x), t).item()), psnr(F.mse_loss(mc_avg(x), t).item()),
                          psnr(mse(lambda w: spat(w[:, :SR * SC].view(-1, SR, SC)))), psnr(mse(net)))
        net.train()
        return out

    print(f"{a.name}: {D} inputs, hidden {a.hidden}, experts {a.experts}, "
          f"{sum(p.numel() for p in net.parameters())} weights", flush=True)
    t0 = time.time()
    for step in range(a.steps):
        x, t = augment(*batch(train, weights, a.batch, True))
        loss = F.mse_loss(net(x), t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 5000 == 0 or step + 1 == a.steps:
            ev = evaluate()
            print(f"  step {step + 1}: " + "; ".join(
                f"{k} vertical {c:.2f}, moved average {d:.2f}, spatial net {s:.2f}, temporal net {m:.2f}"
                for k, (c, d, s, m) in ev.items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    torch.save(net.state_dict(), os.path.join(ROOT, "out", a.name + ".pt"))
    export(net, a, os.path.join(ROOT, "out", a.name + ".h"))


if __name__ == "__main__":
    main()
