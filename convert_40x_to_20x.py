"""Downsample 40x patches and masks to 20x (half width and height).

    python convert_40x_to_20x.py --src data/train_40x --out data/train_20x
"""

import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm

SCALE = 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    src, out = Path(args.src), Path(args.out)
    if src.resolve() == out.resolve():
        raise SystemExit("--out must be different from --src")

    files = sorted(src.rglob("*.png"))
    for path in tqdm(files):
        target = out / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as image:
            size = (int(image.width * SCALE), int(image.height * SCALE))
            method = Image.Resampling.NEAREST if path.name.endswith("_mask.png") else Image.Resampling.LANCZOS
            image.resize(size, method).save(target)
    print(f"Wrote {len(files)} files to {out}")


if __name__ == "__main__":
    main()
