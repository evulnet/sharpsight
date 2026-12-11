# Checks the player's kernel (crates/ss-cuda/kernels/interp.cu) against interp.py: the same
# two frames and the same flow (the hardware's, saved), the same frame out.
#
#   sharpsight flow-test --interp A.png B.png --t 0.5 --png gpu.png
#   sharpsight flow-test --pairs pair.txt --frames DIR --out FLOWS   (pair.txt: "a b", "b a")
#   python check_gpu.py A.png B.png gpu.png FLOWS/a_b.npy FLOWS/b_a.npy 0.5
import sys
import numpy as np
import cv2

import interp


def main():
    a_path, b_path, gpu_path, f01_path, f10_path, t = sys.argv[1:7]
    a = cv2.imread(a_path, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    b = cv2.imread(b_path, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    gpu = cv2.imread(gpu_path, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    h, w = a.shape[:2]
    f01 = interp.to_full(interp.load_hw_flow(f01_path), w, h)
    f10 = interp.to_full(interp.load_hw_flow(f10_path), w, h)
    ours = np.clip(np.round(interp.interpolate(a, b, f01, f10, float(t))), 0, 255)
    d = np.abs(ours - gpu)
    print(f"mean difference {d.mean():.3f} codes, 99.9th percentile {np.percentile(d, 99.9):.1f}, "
          f"over 2 codes {np.mean(d.max(-1) > 2) * 100:.3f}% of pixels")


if __name__ == "__main__":
    main()
