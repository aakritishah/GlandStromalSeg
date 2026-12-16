"""Stitch quadrant prediction masks back into full patches.

    python stitch_quarters.py --src runs/nnunet/quadrants --out runs/nnunet/stitched

File names look like <class>__<patch>_q<0-3>__<anything>.png, for example
cancer__patch2_q0__image_q0.png. Quadrants: q0 top left, q1 top right,
q2 bottom left, q3 bottom right.
"""

import argparse
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

QUAD = re.compile(r"_q([0-3])$")


def parse_name(path):
    parts = path.stem.split("__")
    if len(parts) < 2:
        return None
    match = QUAD.search(parts[1])
    if match is None:
        return None
    return f"{parts[0]}__{parts[1][:match.start()]}", int(match.group(1))


def stitch(quads):
    images = {q: Image.open(p).convert("L") for q, p in quads.items()}
    width, height = images[0].size
    full = Image.new("L", (width * 2, height * 2))
    for q, position in enumerate([(0, 0), (width, 0), (0, height), (width, height)]):
        full.paste(images[q], position)
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(dict)
    for path in sorted(Path(args.src).glob("*.png")):
        parsed = parse_name(path)
        if parsed is None:
            print(f"Skipping (name not recognized): {path.name}")
            continue
        groups[parsed[0]][parsed[1]] = path

    count = 0
    for key, quads in sorted(groups.items()):
        if len(quads) != 4:
            print(f"Skipping {key}: found only quadrants {sorted(quads)}")
            continue
        stitch(quads).save(out / f"{key}.png")
        count += 1
    print(f"Stitched {count} patches into {out}")


if __name__ == "__main__":
    main()
