# Optical flow for lining frames up, simple enough to run the same way in the player (a CUDA
# kernel) as here: dense block matching on a pyramid. At each level, each pixel tries a few
# displacements around its vector from the level below, scoring each by the sum of absolute
# differences over a window around it, and keeps the best. Integer steps at each level, so
# the finest level's vectors are whole pixels; then a sub-pixel step from the costs either
# side (a parabola through them).
#
#   flow(prev, cur) -> [N, 2, H, W]: for each pixel of `cur`, where it was in `prev`
#   (dx, dy in pixels), so warp(prev, f) lines `prev` up with `cur`.
import torch
import torch.nn.functional as F

LEVELS = 3  # the finest, a half, a quarter
COARSE_RADIUS = 3  # displacements tried at the coarsest level: -3..3 each way (12 px at full size)
RADIUS = 1  # and at the finer ones, around the vector from below
WINDOW = 7  # the window scored, a side


def box(x, k):
    return F.avg_pool2d(F.pad(x, (k // 2,) * 4, mode="replicate"), k, stride=1)


def warp(img, f):
    # img: [N, C, H, W]; f: [N, 2, H, W] -> img sampled at (x + dx, y + dy), bilinear, edges
    # repeated.
    N, _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device, dtype=img.dtype),
                            torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    gx = (xs + f[:, 0]) / (W - 1) * 2 - 1
    gy = (ys + f[:, 1]) / (H - 1) * 2 - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="border", align_corners=True)


def _search(prev, cur, f, radius):
    # The best whole-pixel step from f within radius, and the sub-pixel refinement.
    costs = []
    steps = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    for dx, dy in steps:
        g = f + torch.tensor([dx, dy], device=f.device, dtype=f.dtype).view(1, 2, 1, 1)
        costs.append(box((warp(prev, g) - cur).abs(), WINDOW))
    c = torch.cat(costs, 1)  # [N, S, H, W]
    best = c.argmin(1, keepdim=True)
    s = torch.tensor(steps, device=f.device, dtype=f.dtype)  # [S, 2]
    f = f + s[best[:, 0]].permute(0, 3, 1, 2)
    return f, c, best


def _subpixel(prev, cur, f):
    # A parabola through the costs at -1, 0, +1 along each axis.
    out = []
    for axis in range(2):
        e = torch.zeros(1, 2, 1, 1, device=f.device, dtype=f.dtype)
        e[0, axis] = 1
        cm = box((warp(prev, f - e) - cur).abs(), WINDOW)
        c0 = box((warp(prev, f) - cur).abs(), WINDOW)
        cp = box((warp(prev, f + e) - cur).abs(), WINDOW)
        den = cm - 2 * c0 + cp
        d = torch.where(den > 1e-6, 0.5 * (cm - cp) / den.clamp_min(1e-6), torch.zeros_like(den))
        out.append(d.clamp(-0.5, 0.5))
    return f + torch.cat(out, 1)


@torch.no_grad()
def flow(prev, cur, subpixel=True):
    # prev, cur: [N, 1, H, W] luma, 0..1.
    pyr = [(prev, cur)]
    for _ in range(LEVELS - 1):
        p, c = pyr[-1]
        pyr.append((F.avg_pool2d(p, 2, ceil_mode=True), F.avg_pool2d(c, 2, ceil_mode=True)))
    f = None
    for lvl in range(LEVELS - 1, -1, -1):
        p, c = pyr[lvl]
        if f is None:
            f = torch.zeros(p.shape[0], 2, *p.shape[2:], device=p.device, dtype=p.dtype)
            radius = COARSE_RADIUS
        else:
            f = F.interpolate(f, size=p.shape[2:], mode="nearest") * 2
            radius = RADIUS
        f, _, _ = _search(p, c, f, radius)
        # Smooth out lone wrong vectors: each component's median over 3x3.
        f = median3(f)
    return _subpixel(prev, cur, f) if subpixel else f


def median3(f):
    N, C, H, W = f.shape
    u = F.unfold(F.pad(f, (1, 1, 1, 1), mode="replicate"), 3).view(N, C, 9, H, W)
    return u.median(2).values
