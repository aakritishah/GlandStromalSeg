"""Lumen-aware postprocessing of predicted gland masks.

    python lumen_postprocessing.py --preds runs/nnunet/stitched --images data/test_2000 --out runs/nnunet/lumen

A mask named cancer__patch2.png is matched with the image in <images>/cancer/patch2/.
If that folder also holds a ground truth mask, the Dice score is printed.

Bright pixels of the H&E image (gray value >= threshold) are added to the
prediction, followed by opening, small-object removal, closing and dilation.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

SMALL_KERNEL = np.ones((3, 3), np.uint8)
LARGE_KERNEL = np.ones((5, 5), np.uint8)


def dice_score(a, b):
    a, b = a > 0, b > 0
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else 2.0 * (a & b).sum() / total


def remove_small_objects(mask, min_size):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_size
    return (keep[labels] * 255).astype(np.uint8)


def postprocess(prediction, gray, threshold=240, min_size=200):
    lumen = gray >= threshold
    mask = (((prediction > 0) | lumen) * 255).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SMALL_KERNEL, iterations=2)
    mask = remove_small_objects(mask, min_size)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, LARGE_KERNEL, iterations=3)
    return cv2.dilate(mask, LARGE_KERNEL, iterations=1)


def find_files(images, stem):
    """Return (H&E image, ground truth mask or None) for a prediction name."""
    target = images.joinpath(*stem.split("__"))
    if target.with_suffix(".png").is_file():
        image, folder = target.with_suffix(".png"), target.parent
    else:
        folder = target
        candidates = [p for p in folder.glob("*.png") if "mask" not in p.name.lower()]
        image = candidates[0] if len(candidates) == 1 else None
    masks = sorted(folder.glob("*mask*.png")) if folder.is_dir() else []
    return image, masks[0] if len(masks) == 1 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preds", required=True, help="folder of predicted masks")
    parser.add_argument("--images", required=True, help="folder of the original H&E patches")
    parser.add_argument("--out", required=True)
    parser.add_argument("--threshold", type=int, default=240, help="gray level for lumen, 0-255")
    parser.add_argument("--min_size", type=int, default=200, help="smallest object kept, in pixels")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in sorted(Path(args.preds).glob("*.png")):
        image_path, gt_path = find_files(Path(args.images), path.stem)
        if image_path is None:
            print(f"Skipping {path.name}: no matching image")
            continue
        prediction = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray.shape != prediction.shape:
            gray = cv2.resize(gray, (prediction.shape[1], prediction.shape[0]))
        mask = postprocess(prediction, gray, args.threshold, args.min_size)
        cv2.imwrite(str(out / path.name), mask)

        if gt_path:
            truth = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
            if truth.shape != mask.shape:
                truth = cv2.resize(truth, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            print(f"{path.stem}: Dice before {dice_score(prediction, truth):.4f}, after {dice_score(mask, truth):.4f}")


if __name__ == "__main__":
    main()
