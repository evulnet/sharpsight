# Frame interpolation without a network: what the player's kernel does
# (crates/ss-cuda/kernels/interp.cu), in NumPy and OpenCV, so the two can be checked against
# each other and the network has a baseline to beat.
#
# Given frames A (t = 0) and B (t = 1) and the flow both ways (A to B: where each pixel of A
# is in B), the frame at t:
#   1. The flow from the new frame back to each, Super SloMo's approximation (Jiang et al.
#      2018), which assumes the motion's the same through the gap:
#        F_t0 = -(1 - t) t F_01 + t^2 F_10,   F_t1 = (1 - t)^2 F_01 - t (1 - t) F_10
#   2. Each frame sampled there (bilinear).
#   3. Weighted by nearness in time and by how far the flow there agrees with the flow
#      back (forward then backward should return where it started; where it doesn't, the
#      pixel's hidden in the other frame, or the flow's wrong), then blended.
#
# Flow comes as (h, w, 2) float32 pixels, at a grid (the hardware's 1, 2 or 4) or full size;
# it's spread to full size bilinearly, cell centres as pixel centres (cv2.resize's, and the
# kernel's).
import numpy as np
import cv2

SIGMA = 1.5  # pixels of disagreement at which a frame's weight falls to 1/e


def to_full(flow, w, h):
    """Flow at a grid, spread to w x h (its vectors are in full-size pixels already)."""
    if flow.shape[1] == w and flow.shape[0] == h:
        return flow.astype(np.float32)
    return cv2.resize(flow.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def sample(img, fx, fy):
    """img at (fx, fy) per pixel, bilinear, edges held."""
    return cv2.remap(img, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def interpolate(a, b, f01, f10, t, sigma=SIGMA):
    """The frame at t from frames a, b (h, w, c float32) and full-size flows f01, f10."""
    h, w = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ft0 = -(1 - t) * t * f01 + t * t * f10
    ft1 = (1 - t) * (1 - t) * f01 - t * (1 - t) * f10
    ax, ay = gx + ft0[..., 0], gy + ft0[..., 1]
    bx, by = gx + ft1[..., 0], gy + ft1[..., 1]
    sa, sb = sample(a, ax, ay), sample(b, bx, by)

    def disagreement(px, py, fwd, back):
        # The forward flow where the pixel came from, then the backward flow where that lands.
        f = sample(fwd, px, py)
        r = sample(back, px + f[..., 0], py + f[..., 1])
        return np.hypot(f[..., 0] + r[..., 0], f[..., 1] + r[..., 1])

    ea = disagreement(ax, ay, f01, f10)
    eb = disagreement(bx, by, f10, f01)
    wa = (1 - t) * np.exp(-(ea / sigma) ** 2)
    wb = t * np.exp(-(eb / sigma) ** 2)
    total = wa + wb
    # Where neither's trusted, the plain blend of the two moved frames.
    fallback = total < 1e-3
    wa = np.where(fallback, 1 - t, wa)
    wb = np.where(fallback, t, wb)
    total = wa + wb
    if a.ndim == 3:
        wa, wb, total = wa[..., None], wb[..., None], total[..., None]
    return (wa * sa + wb * sb) / total


def grey(rgb):
    """BT.709 luma of values as stored, 0 to 255 uint8 (what the flow hardware is given)."""
    y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


_dis = None


def dis_flow(a_grey, b_grey):
    """OpenCV's DIS flow from a to b (full size, float32 pixels): a stand-in for the
    hardware's until its flow is saved."""
    global _dis
    if _dis is None:
        _dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _dis.calc(a_grey, b_grey, None)


def load_hw_flow(path):
    """The hardware's flow as `sharpsight flow-test --pairs` saved it: int16 S10.5 to float
    pixels."""
    return np.load(path).astype(np.float32) / 32.0
