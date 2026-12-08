# Downloads Tears of Steel's 1080p frames (lossless PNG, 1920x800, about 38 GB; CC BY 3.0,
# (c) Blender Foundation, mango.blender.org) from Xiph into ROOT/png. Frames already there
# are skipped, so it can be stopped and run again.
#
#   python fetch_frames.py [--first 1] [--last 17620] [--jobs 8]
import argparse, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.environ.get("TEXTURE_TRAIN_DIR", "texture-train-data")
URL = "https://media.xiph.org/tearsofsteel/tearsofsteel-1080-png/graded_edit_final_{:05d}.png"


def fetch(i, out):
    path = os.path.join(out, f"{i:05d}.png")
    if os.path.exists(path):
        return 0
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL.format(i), headers={"User-Agent": "texture-train"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if not data.startswith(b"\x89PNG"):
                raise IOError("not a PNG")
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return len(data)
        except Exception as e:
            if attempt == 4:
                print(f"frame {i}: {e}", flush=True)
                return 0
            time.sleep(2 + 4 * attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=17620)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    out = os.path.join(ROOT, "png")
    os.makedirs(out, exist_ok=True)
    t0, got, done = time.time(), 0, 0
    frames = range(a.first, a.last + 1)
    with ThreadPoolExecutor(a.jobs) as pool:
        for n in pool.map(lambda i: fetch(i, out), frames):
            got += n
            done += 1
            if done % 250 == 0:
                mb = got / 1e6
                print(f"{done}/{len(frames)} frames, {mb:.0f} MB, {mb / (time.time() - t0):.1f} MB/s", flush=True)
    missing = [i for i in frames if not os.path.exists(os.path.join(out, f"{i:05d}.png"))]
    print(f"done: {len(frames) - len(missing)} of {len(frames)} frames" + (f", missing {missing[:10]}" if missing else ""))
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
