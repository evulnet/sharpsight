# Sharpsight's SDR to HDR (crates/ss-cuda/kernels/hdr.cu) in NumPy, and what it does to
# real frames and to a gradient. There's no HDR original to score against: this measures
# what the curve does (how bright the middle tones and highlights end up, how much of the
# frame goes bright, and how big the steps in a stretched gradient get). Comparing with
# RTX HDR needs the GPU (screenshots of both).
#
#   python sdr_to_hdr.py [--frames N]     (frames from $TOS_PNG)
import argparse, os
import numpy as np
import cv2

PNG = os.environ.get("TOS_PNG", "png")
KNEE = 0.4
M709_2020 = np.array([[0.6274040, 0.3292820, 0.0433136],
                      [0.0690970, 0.9195400, 0.0113612],
                      [0.0163916, 0.0880132, 0.8955950]], np.float32)


def look(sdr_white=203.0, middle_gray=50, contrast=100, saturation=100, peak=650):
    white = sdr_white * middle_gray / 50
    return dict(white=white, peak=max(peak, white), knee=KNEE, bend=1.5 + 1.5 * contrast / 100,
                saturation=saturation / 100)


def stretch(y, l):
    top = l["peak"] / l["white"]
    r = (top - l["knee"]) / (1 - l["knee"])
    u = np.clip((y - l["knee"]) / (1 - l["knee"]), 0, 1)
    return np.where(y <= l["knee"], y, l["knee"] + (1 - l["knee"]) * (u + (r - 1) * u ** l["bend"]))


def pq(y):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = np.maximum(y, 0) ** m1
    return ((c1 + c2 * p) / (1 + c3 * p)) ** m2


def to_hdr(rgb8, l):
    """SDR RGB (uint8, BT.709) to (nits in BT.709, PQ codes 0..1023 in BT.2020), no dither."""
    lin = (rgb8.astype(np.float32) / 255) ** 2.4
    y = lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    out = stretch(y, l)
    safe = np.maximum(y, 1e-6)[..., None]
    o = np.where(y[..., None] > 1e-6, out[..., None] * (1 + l["saturation"] * (lin / safe - 1)), lin)
    nits = np.maximum(o, 0) * l["white"]
    codes = np.round(pq((nits @ M709_2020.T) / 10000) * 1023)
    return nits, codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=48)
    a = ap.parse_args()
    names = sorted(f for f in os.listdir(PNG) if f.endswith(".png"))
    # Spread through the film, past the black opening.
    picks = names[len(names) // 20 :: max(1, len(names) // a.frames)][: a.frames]
    frames = [cv2.imread(os.path.join(PNG, n), cv2.IMREAD_COLOR)[..., ::-1] for n in picks]
    print(f"{len(frames)} Tears of Steel frames; SDR white 203 nits; peak 650 (RTX HDR's defaults)")
    print("setting                 mean nits  median  99th pct  peak   frame over 300 nits   SDR's mean")
    for name, kw in [("default", {}), ("contrast 50", {"contrast": 50}), ("contrast 150", {"contrast": 150}),
                     ("peak 1000", {"peak": 1000}), ("middle grey 70", {"middle_gray": 70})]:
        l = look(**kw)
        ys, sdr = [], []
        for f in frames:
            nits, _ = to_hdr(f, l)
            ys.append((nits @ np.array([0.2126, 0.7152, 0.0722])).ravel())
            sdr.append((((f.astype(np.float32) / 255) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])).ravel() * 203)
        y, s = np.concatenate(ys), np.concatenate(sdr)
        print(f"{name:<22} {y.mean():9.1f} {np.median(y):7.1f} {np.percentile(y, 99):9.1f} {y.max():6.0f}"
              f"   {np.mean(y > 300) * 100:12.2f}%        {s.mean():7.1f}")
    # A grey ramp: the PQ steps between neighbouring 8-bit codes, where it's stretched.
    l = look()
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, 1)
    _, codes = to_hdr(ramp, l)
    steps = np.diff(codes[:, 1])
    knee_code = int(np.ceil(KNEE ** (1 / 2.4) * 255))
    print(f"\ngrey ramp, default: stretch starts at code {knee_code}; PQ (10-bit) steps between 8-bit codes:"
          f" {steps[knee_code - 20:knee_code].mean():.2f} below it, {steps[knee_code:230].mean():.2f} from it to 230,"
          f" {steps[230:].mean():.2f} above 230 (most {steps.max():.0f});"
          f" SDR shown as SDR: {np.diff(np.round(pq(((np.arange(256) / 255) ** 2.4 * 203) / 10000) * 1023))[230:].mean():.2f}")


if __name__ == "__main__":
    main()
