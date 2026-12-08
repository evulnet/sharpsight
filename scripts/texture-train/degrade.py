# Makes "phone" versions of runs of Tears of Steel's lossless frames: what a phone's camera
# does to skin. Its noise reduction (spatial, and temporal across frames) takes out the fine
# texture with the noise, sharpening puts edges back, and HEVC at a phone's bitrate is
# what's left. Each run gets its own settings from a range, so the network sees many phones.
#
#   python degrade.py [--shots shots.json] [--set name]
#
# For each run [first, frames] in ROOT/<shots>: ROOT/<set>/<first>.mp4 (the phone version),
# <first>.npz with the clean and phone luma (uint8 [frames, H, W], BT.709, limited range),
# and the skin mask (packed bits: faces found, skin-coloured, away from strong edges).
import argparse, json, os, subprocess
import numpy as np
import cv2

FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
ROOT = os.environ.get("TEXTURE_TRAIN_DIR", "texture-train-data")
W, H, FPS = 1920, 800, 24
YUV = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"


def phone(rng):
    # A phone's processing, drawn from a range. Returns the filter chain and the bitrate.
    # LGPL FFmpeg's denoisers, as stand-ins for a phone's: temporal averaging (as a phone
    # merges frames) with an edge-keeping blur, or a 3D FFT denoiser, or non-local means.
    ata = f"atadenoise=0a={rng.uniform(0.02, 0.06):.3f}:1a={rng.uniform(0.02, 0.06):.3f}:s={rng.choice([5, 7, 9])}"
    k = rng.random()
    if k < 0.4:
        nr = f"{ata},bilateral=sigmaS={rng.uniform(1.5, 4):.1f}:sigmaR={rng.uniform(0.03, 0.08):.3f}"
    elif k < 0.7:
        nr = f"fftdnoiz=sigma={rng.uniform(4, 10):.1f}:prev=1:next=1"
    else:
        nr = f"{ata},nlmeans=s={rng.uniform(2.5, 5):.1f}:p=7:r=11"
    sharp = f"unsharp=lx=5:ly=5:la={rng.uniform(0.3, 1.0):.2f}:cx=5:cy=5:ca=0"
    # Phones' 1080p30 HEVC is about 0.15 to 0.3 bits a pixel; these frames are 1920x800 at 24.
    mbps = rng.uniform(0.15, 0.3) * W * H * FPS / 1e6
    return f"{nr},{sharp}", mbps


def frames(first, n):
    return ["-framerate", str(FPS), "-start_number", str(first), "-i", os.path.join(ROOT, "png", "%05d.png"),
            "-frames:v", str(n)]


def read_y(args):
    raw = subprocess.run([FFMPEG, "-v", "error", *args, "-an", "-vf", f"{YUV},extractplanes=y",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def skin_mask(first, n, y):
    # Faces (found on a half-size picture), skin-coloured, away from strong edges.
    raw = subprocess.run([FFMPEG, "-v", "error", *frames(first, n), "-vf", f"scale={W // 2}:{H // 2}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, H // 2, W // 2, 3)
    # YuNet (OpenCV's face detector; its model, MIT, from opencv_zoo, in ROOT/models).
    det = cv2.FaceDetectorYN.create(os.path.join(ROOT, "models", "face_detection_yunet_2023mar.onnx"), "",
                                    (W // 2, H // 2), 0.85)
    masks = np.zeros((len(rgb), H, W), bool)
    for i, im in enumerate(rgb):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        _, found = det.detect(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        boxes = [] if found is None else [tuple(int(v) for v in f[:4]) for f in found]
        face = np.zeros(g.shape, bool)
        for x, y0, w, h in boxes:
            # The detector's box: brows to chin, cheek to cheek.
            face[max(0, y0):max(0, y0 + h), max(0, x):max(0, x + w)] = True
        ycc = cv2.cvtColor(im, cv2.COLOR_RGB2YCrCb).astype(np.int16)
        cr, cb = ycc[..., 1], ycc[..., 2]
        skin = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (ycc[..., 0] > 40)
        m = cv2.resize((face & skin).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        # Away from strong edges (eyes, lips, the face's outline): texture, not edges.
        blur = cv2.GaussianBlur(y[i].astype(np.float32), (0, 0), 1.6)
        grad = np.hypot(cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1))
        edge = cv2.dilate((grad > 40).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        masks[i] = cv2.erode((m & ~edge).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", default="shots.json")
    ap.add_argument("--set", default="phone")
    a = ap.parse_args()
    out = os.path.join(ROOT, a.set)
    os.makedirs(out, exist_ok=True)
    runs = json.load(open(os.path.join(ROOT, a.shots)))
    for first, n, *_ in runs:
        path = os.path.join(out, f"{first:05d}")
        if os.path.exists(path + ".npz"):
            continue
        rng = np.random.default_rng(first)
        chain, mbps = phone(rng)
        enc = [FFMPEG, "-v", "error", "-y", *frames(first, n), "-vf", f"{chain},{YUV}", "-c:v", "hevc_nvenc",
               "-preset", "p5", "-rc", "vbr", "-b:v", f"{mbps:.1f}M", "-maxrate", f"{mbps * 1.5:.1f}M",
               "-bufsize", f"{mbps * 2:.1f}M", "-g", "30", "-color_primaries", "bt709",
               "-color_trc", "bt709", "-colorspace", "bt709", path + ".mp4"]
        subprocess.run(enc, check=True)
        clean = read_y(frames(first, n))
        deg = read_y(["-i", path + ".mp4"])
        mask = skin_mask(first, n, clean)
        np.savez(path + ".npz", clean=clean, phone=deg, mask=np.packbits(mask, axis=-1), first=first,
                 chain=chain, mbps=mbps)
        print(f"{first}: {n} frames, {chain}, {mbps:.1f} Mb/s, skin {mask.mean() * 100:.1f}%", flush=True)
    json.dump({"set": a.set, "runs": runs}, open(os.path.join(out, "runs.json"), "w"))


if __name__ == "__main__":
    main()
