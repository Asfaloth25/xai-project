"""Detection quality report: per-animal / per-class statistics and contact sheets
of the selected crops (runs/detection_review/<animal>.jpg) for visual checks.

Usage: uv run python scripts/review_detections.py [--min-conf 0.1] [--sheets 16]
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.detection import crop_region, load_detections, select_boxes  # noqa: E402

IMAGES = ROOT / "data" / "images"
OUT = ROOT / "runs" / "detection_review"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-conf", type=float, default=0.1)
    ap.add_argument("--sheets", type=int, default=16, help="crops per contact sheet (0 = none)")
    args = ap.parse_args()

    dets = load_detections(ROOT / "data" / "processed" / "detections.csv")
    type_name = {r["animal_name"]: r["type_name"]
                 for r in csv.DictReader(open(ROOT / "data" / "processed" / "zoo_visual.csv"))}
    by_animal = defaultdict(list)
    for (animal, fn), boxes in dets.items():
        by_animal[animal].append((fn, boxes))

    OUT.mkdir(parents=True, exist_ok=True)
    per_class = defaultdict(lambda: [0, 0])
    rows = []
    for animal in sorted(by_animal):
        items = by_animal[animal]
        hit = [(fn, select_boxes(b, args.min_conf)) for fn, b in items]
        n_hit = sum(1 for _, s in hit if s)
        multi = sum(1 for _, b in items if len(select_boxes(b, args.min_conf, 99)) > 1)
        areas = [s[0].area for _, s in hit if s]
        rows.append((animal, type_name[animal], len(items), n_hit / len(items), multi / len(items),
                     sum(areas) / max(len(areas), 1)))
        per_class[type_name[animal]][0] += n_hit
        per_class[type_name[animal]][1] += len(items)

        if args.sheets:
            sample = random.Random(0).sample(hit, min(args.sheets, len(hit)))
            tile, cols = 160, 4
            sheet = Image.new("RGB", (cols * tile, ((len(sample) + cols - 1) // cols) * tile), "gray")
            for k, (fn, sel) in enumerate(sample):
                img = Image.open(IMAGES / animal / fn).convert("RGB")
                if sel:
                    img = img.crop(crop_region(sel[0], *img.size))
                img.thumbnail((tile, tile))
                pos = ((k % cols) * tile, (k // cols) * tile)
                sheet.paste(img, pos)
                if not sel:  # no detection: full image, red frame
                    ImageDraw.Draw(sheet).rectangle(
                        [pos, (pos[0] + img.width - 1, pos[1] + img.height - 1)], outline="red", width=4)
            sheet.save(OUT / f"{animal}.jpg", quality=85)

    print(f"{'animal':12s} {'class':13s} {'imgs':>5s} {'detected':>9s} {'multi':>6s} {'area':>5s}")
    for animal, cls, n, rate, multi, area in sorted(rows, key=lambda r: r[3]):
        print(f"{animal:12s} {cls:13s} {n:5d} {rate:9.0%} {multi:6.0%} {area:5.2f}")
    print("\nper class:", ", ".join(f"{c} {h / t:.0%} ({t})" for c, (h, t) in sorted(per_class.items())))
    print(f"contact sheets in {OUT}")


if __name__ == "__main__":
    main()
