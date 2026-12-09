# More training data for the upscaler, from other Blender films (CC BY: Sintel, Big Buck
# Bunny), whose 1080p releases are compressed: halved to 960 wide they're clean enough to be
# the originals (the compression mostly goes in the shrinking), and halved again, then
# encoded as make_lowres.py's training kinds are (from the halved frames, as grey 4:2:0),
# they're what's upscaled. The film's
# shrunk with a filter that doesn't alias; the second halving's filter is picked at random.
#
#   python make_extra.py NAME FILM [--runs 60] [--crop W:H] [--fps-half]
#
# Runs of 32 frames spread evenly through the film (its first and last twentieth skipped:
# titles and credits), each moved on past any cut. Writes ROOT/train-NAME/<kind>/<i>.mp4,
# ROOT/train-NAME/orig/<i>.npy (uint8 luma [frames, h, 960]) and runs.json, as for
# ROOT/train.
import argparse, json, os, subprocess, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "upscale-bench"))
from make_lowres import TRAIN_KINDS, FILTERS, COLOUR  # noqa: E402

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("UPSCALE_BENCH_DIR", "upscale-bench-data")
N = 32
TV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


def probe(film):
    # Duration (s), and the picture's width and height.
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height:format=duration", "-of", "json", film],
                         capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    return float(j["format"]["duration"]), j["streams"][0]["width"], j["streams"][0]["height"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("film")
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--crop", help="W:H of the picture inside black bars, centred")
    ap.add_argument("--fps-half", action="store_true", help="every other frame (a 60 fps film as 30)")
    a = ap.parse_args()
    root = os.path.join(ROOT, f"train-{a.name}")
    for k in [*TRAIN_KINDS, "orig"]:
        os.makedirs(os.path.join(root, k), exist_ok=True)
    d, fw, fh = probe(a.film)
    if a.crop:
        fw, fh = (int(v) for v in a.crop.split(":"))
    sh = round(240 * fh / fw / 2) * 2
    pre = (f"crop={a.crop}," if a.crop else "") + ("select='not(mod(n,2))'," if a.fps_half else "")
    runs = []
    for i in range(a.runs):
        at = d * (0.05 + 0.9 * i / a.runs)
        # Twice the run, as small grey frames, to find a stretch of N without a cut.
        frames = N * 2 + 8
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", f"{at:.3f}", "-i", a.film, "-an", "-sn", "-vf",
                              f"{pre}scale=240:-2,format=gray", "-fps_mode", "passthrough", "-frames:v", str(frames),
                              "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        g = np.frombuffer(raw, np.uint8).reshape(-1, sh, 240).astype(np.float32)
        diff = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
        cuts = np.flatnonzero(diff > 25)
        start = 0
        for c in cuts:
            if c + 1 - start >= N:
                break
            start = c + 1
        if len(g) - start < N or any(start <= c < start + N - 1 for c in cuts):
            print(i, "no run without a cut, skipped", flush=True)
            continue
        if g[start:start + N].std() < 4:
            print(i, "flat, skipped", flush=True)
            continue
        src = ["-ss", f"{at:.3f}", "-i", a.film, "-an", "-sn"]
        half = f"{pre}scale=960:-2:flags=lanczos"
        orig = os.path.join(root, "orig", f"{i:05d}.npy")
        raw = subprocess.run([FFMPEG, "-v", "error", *src, "-vf", f"{half},{TV},extractplanes=y", "-fps_mode",
                              "passthrough", "-frames:v", str(start + N), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
        h = len(raw) // (960 * (start + N))
        h -= h % 4
        y = np.frombuffer(raw, np.uint8).reshape(start + N, -1, 960)[start:, :h]
        np.save(orig, y)
        rng = np.random.default_rng(i)
        # Shrunk and encoded from the originals themselves (so the frames line up), as
        # 4:2:0 with grey colour: only luma's trained on. Tagged as the output is (untagged,
        # FFmpeg would convert the colours on the way).
        yuv = np.full((N, h * 960 * 3 // 2), 128, np.uint8)
        yuv[:, :h * 960] = y.reshape(N, -1)
        for kind, enc in TRAIN_KINDS.items():
            flt = FILTERS[rng.integers(len(FILTERS))]
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"960x{h}",
                            *COLOUR, "-color_range", "tv", "-framerate", "24", "-i", "-", "-vf",
                            f"scale=480:{h // 2}:flags={flt}:in_range=tv:out_range=tv", *enc, *COLOUR, "-color_range", "tv",
                            os.path.join(root, kind, f"{i:05d}.mp4")], input=yuv.tobytes(), check=True)
        runs.append([i, N, 0, 0, 0])
        print(i, flush=True)
    json.dump(runs, open(os.path.join(root, "runs.json"), "w"))


if __name__ == "__main__":
    main()
