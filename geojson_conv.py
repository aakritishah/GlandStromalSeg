"""Turn QuPath GeoJSON annotations into binary masks, one folder per patch.

    python geojson_conv.py --geojson data/geojsons --images data/patches --out data/annotations
"""

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--geojson", required=True, help="folder with .geojson files")
    parser.add_argument("--images", required=True, help="folder with the matching .png patches")
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", type=int, default=2000, help="patch size if the .png is missing")
    args = parser.parse_args()

    for geojson_path in sorted(Path(args.geojson).glob("*.geojson")):
        patch_id = geojson_path.stem.replace("_png", "")
        folder = Path(args.out) / patch_id
        folder.mkdir(parents=True, exist_ok=True)

        image_path = Path(args.images) / f"{patch_id}.png"
        if image_path.exists():
            size = Image.open(image_path).size
            shutil.copy(image_path, folder / image_path.name)
        else:
            size = (args.size, args.size)
            print(f"Warning: no .png for {geojson_path.name}")

        data = json.loads(geojson_path.read_text())
        features = data["features"] if isinstance(data, dict) and "features" in data else data

        mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(mask)
        for feature in features:
            geometry = feature.get("geometry", {})
            if geometry.get("type") == "Polygon":
                polygons = [geometry["coordinates"]]
            elif geometry.get("type") == "MultiPolygon":
                polygons = geometry["coordinates"]
            else:
                continue
            for polygon in polygons:
                draw.polygon([(x, y) for x, y in polygon[0]], fill=255)   # outer ring only
        mask.save(folder / f"{patch_id}_mask.png")


if __name__ == "__main__":
    main()
