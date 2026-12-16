"""Build the nnU-Net v2 dataset (Dataset101_EpiSeg) from annotated patches.

    python make_nnunet_dataset.py --src data/train_20x --out nnunet_data/nnUNet_raw

--src holds one folder per patch with XXX.png and XXX_mask.png. The split is
85/15 (seed 42): imagesTr/labelsTr for training, imagesTs/labelsTs held out.
Masks are written with labels 0 (background) and 1 (epithelium).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def collect_pairs(src):
    pairs = []
    for patch_dir in sorted(src.iterdir()):
        if not patch_dir.is_dir():
            continue
        for mask_path in sorted(patch_dir.glob("*_mask.png")):
            image_path = patch_dir / (mask_path.stem[:-len("_mask")] + ".png")
            if image_path.exists():
                pairs.append((image_path, mask_path))
            else:
                print(f"No image for {mask_path}, skipping")
    if not pairs:
        sys.exit(f"No image/mask pairs found under {src}")
    return pairs


def write_split(pairs, root, split, start):
    images, labels = root / f"images{split}", root / f"labels{split}"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    for index, (image_path, mask_path) in enumerate(pairs, start):
        Image.open(image_path).convert("RGB").save(images / f"case_{index:04d}_0000.png")
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = mask > (127 if mask.max() > 1 else 0)
        Image.fromarray(mask.astype(np.uint8)).save(labels / f"case_{index:04d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", default=os.environ.get("nnUNet_raw", "nnunet_data/nnUNet_raw"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = collect_pairs(Path(args.src))
    random.seed(args.seed)
    random.shuffle(pairs)
    n_train = max(1, round(len(pairs) * 0.85))

    root = Path(args.out) / "Dataset101_EpiSeg"
    if root.exists() and any(root.iterdir()):
        sys.exit(f"{root} already has files in it. Move it away or choose another --out.")
    write_split(pairs[:n_train], root, "Tr", 0)
    write_split(pairs[n_train:], root, "Ts", n_train)

    dataset = {
        "name": "EpiSeg",
        "description": "Epithelium segmentation from color-normalized prostate H&E patches (20x).",
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "epithelium": 1},
        "numTraining": n_train,
        "file_ending": ".png",
    }
    (root / "dataset.json").write_text(json.dumps(dataset, indent=4))
    print(f"{n_train} training and {len(pairs) - n_train} held-out patches written to {root}")


if __name__ == "__main__":
    main()
