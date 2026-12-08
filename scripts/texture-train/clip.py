# A video to judge by eye, in motion: test runs side by side (the phone version, each
# METHOD's, the clean frames), cropped around the faces, in colour (each picture's luma,
# with the phone version's colour). Written to ROOT/clip-<name>.mp4.
#
#   python clip.py NAME FIRST [FIRST...] --methods dir:PATH [...] [--width 640]
import argparse, os, subprocess
import numpy as np
from score import ROOT, W, H, FFMPEG, method_y


def chroma(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-an", "-vf",
                          "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H * W * 3 // 2)
    return f[:, H * W:].reshape(-1, 2, H // 2, W // 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("firsts", type=int, nargs="+")
    ap.add_argument("--methods", nargs="+", default=[])
    ap.add_argument("--set", default="phone")
    ap.add_argument("--width", type=int, default=640)
    a = ap.parse_args()
    cw = a.width
    out = os.path.join(ROOT, f"clip-{a.name}.mp4")
    panels = 2 + len(a.methods)
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                            f"{cw * panels}x{H}", "-r", "24", "-i", "-", "-c:v", "hevc_nvenc",
                            "-preset", "p7", "-rc", "constqp", "-qp", "12", "-color_primaries", "bt709",
                            "-color_trc", "bt709", "-colorspace", "bt709", out], stdin=subprocess.PIPE)
    for first in a.firsts:
        d = np.load(os.path.join(ROOT, a.set, f"{first:05d}.npz"))
        mask = np.unpackbits(d["mask"], axis=-1)[..., :W].astype(bool)
        xs = np.nonzero(mask.any(axis=(0, 1)))[0]
        cx = int(xs.mean()) if len(xs) else W // 2
        x0 = max(0, min(cx - cw // 2, W - cw)) // 2 * 2
        uv = chroma(os.path.join(ROOT, a.set, f"{first:05d}.mp4"))
        ys = [d["phone"]] + [method_y(m, d, first, a.set) for m in a.methods] + [d["clean"]]
        for t in range(len(d["phone"])):
            y = np.concatenate([v[t][:, x0:x0 + cw] for v in ys], 1)
            c = np.concatenate([uv[t][:, :, x0 // 2:(x0 + cw) // 2]] * panels, 2)
            enc.stdin.write(y.tobytes() + c[0].tobytes() + c[1].tobytes())
    enc.stdin.close()
    enc.wait()
    print(out)


if __name__ == "__main__":
    main()
