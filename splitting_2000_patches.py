"""Split 2000x2000 patches and masks into four 1000x1000 quadrants.

    python splitting_2000_patches.py --src data/test_2000 --out data/test_quadrants

Input:  <src>/<cancer|non-cancer>/<patch>/{image.png, epithelium_mask.png}
Output: <out>/<cancer|non-cancer>/<patch>_q0 ... <patch>_q3

    +----+----+
    | q0 | q1 |
    +----+----+
    | q2 | q3 |
    +----+----+
"""

import argparse
from pathlib import Path

from PIL import Image

PATCH = 1000
MASK_NAME = "epithelium_mask.png"
QUADRANTS = {"q0": (0, 0), "q1": (0, PATCH), "q2": (PATCH, 0), "q3": (PATCH, PATCH)}   # (row, column)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    for category in ["cancer", "non-cancer"]:
        folder = Path(args.src) / category
        if not folder.is_dir():
            print(f"Not found, skipping: {folder}")
            continue
        for patch in sorted(p for p in folder.iterdir() if p.is_dir()):
            images = [p for p in patch.glob("*.png") if p.name != MASK_NAME]
            mask_path = patch / MASK_NAME
            if len(images) != 1 or not mask_path.exists():
                print(f"Skipping {patch.name}: need one image and {MASK_NAME}")
                continue
            image, mask = Image.open(images[0]), Image.open(mask_path)
            if image.size != (2 * PATCH, 2 * PATCH) or mask.size != image.size:
                print(f"Skipping {patch.name}: expected {2 * PATCH} x {2 * PATCH}")
                continue
            for name, (row, col) in QUADRANTS.items():
                target = Path(args.out) / category / f"{patch.name}_{name}"
                target.mkdir(parents=True, exist_ok=True)
                box = (col, row, col + PATCH, row + PATCH)
                image.crop(box).save(target / f"{images[0].stem}_{name}.png")
                mask.crop(box).save(target / f"{mask_path.stem}_{name}.png")
            print(f"Split {category}/{patch.name}")


if __name__ == "__main__":
    main()
