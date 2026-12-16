"""Smooth the stitching seams of full-size masks (morphological closing).

    python smooth.py --src runs/nnunet/stitched --out runs/nnunet/smoothed

Only a band around the vertical and horizontal mid-lines is changed. The pixel
sizes below assume 2000x2000 masks.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

BAND_PX = 10          # half-width of the seam band
KERNEL_SIZE = 20      # elliptical closing kernel
THRESHOLD = 127


def smooth_seams(mask):
    height, width = mask.shape[:2]
    _, binary = cv2.threshold(mask, THRESHOLD, 255, cv2.THRESH_BINARY)

    band = np.zeros((height, width), dtype=np.uint8)
    band[max(0, height // 2 - BAND_PX):min(height, height // 2 + BAND_PX), :] = 255
    band[:, max(0, width // 2 - BAND_PX):min(width, width // 2 + BAND_PX)] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_SIZE, KERNEL_SIZE))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    result = binary.copy()
    result[band > 0] = closed[band > 0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    src, out = Path(args.src), Path(args.out)

    for path in sorted(src.rglob("*.png")):
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"Could not read {path}")
            continue
        target = out / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), smooth_seams(mask))
        print(f"Smoothed {path.name}")


if __name__ == "__main__":
    main()
