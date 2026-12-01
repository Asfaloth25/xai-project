"""Galleries of photos kept and dropped by the detection filter, one image per outcome:
runs/detection_review/gallery_<kept|no_animal|tiny|grayscale>.jpg

Every tile is the full photo with the boxes drawn:
  green  = main box (the crop used for training), with a dashed crop outline
  yellow = other boxes above min_conf (other animals)
  red    = boxes below min_conf (ignored)
Caption: animal name and confidence of the best box.

Usage: uv run python scripts/filter_gallery.py [--n 12] [--seed 0]
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import filter_image, load_gray_flags  # noqa: E402
from xai.detection import load_detections  # noqa: E402

OUT = ROOT / "runs" / "detection_review"
TILE, COLS, CAPTION = 240, 4, 22


def draw_tile(path, boxes, region, f):
    img = Image.open(path).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    lw = max(2, W // 150)
    for k, b in enumerate(boxes):
        xy = [b.x1 * W, b.y1 * H, b.x2 * W, b.y2 * H]
        color = "lime" if (k == 0 and b.conf >= f["min_conf"]) else (
            "yellow" if b.conf >= f["min_conf"] else "red")
        d.rectangle(xy, outline=color, width=lw)
    if region:
        x1, y1, x2, y2 = region
        for i in range(x1, x2, 12):  # dashed crop outline
            d.line([(i, y1), (min(i + 6, x2), y1)], fill="white", width=lw)
            d.line([(i, y2 - 1), (min(i + 6, x2), y2 - 1)], fill="white", width=lw)
        for j in range(y1, y2, 12):
            d.line([(x1, j), (x1, min(j + 6, y2))], fill="white", width=lw)
            d.line([(x2 - 1, j), (x2 - 1, min(j + 6, y2))], fill="white", width=lw)
    img.thumbnail((TILE, TILE))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))
    f, c = cfg["data"]["filter"], cfg["data"]["crop"]
    det_path = ROOT / cfg["data"]["detections"]
    dets, gray = load_detections(det_path), load_gray_flags(det_path)
    images = ROOT / cfg["data"]["images"]

    groups = defaultdict(list)
    for (animal, fn), boxes in dets.items():
        path = images / animal / fn
        if path.exists():
            reason, region = filter_image(path, boxes, gray[(animal, fn)], f, c)
            groups[reason or "kept"].append((animal, path, boxes, region))

    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for name in ["kept", "no_animal", "tiny", "grayscale"]:
        items = groups.get(name, [])
        # Spread the sample over animals: at most one photo per animal while possible.
        by_animal = defaultdict(list)
        for it in items:
            by_animal[it[0]].append(it)
        animals = list(by_animal)
        rng.shuffle(animals)
        sample = []
        while len(sample) < min(args.n, len(items)):
            for a in animals:
                if by_animal[a] and len(sample) < args.n:
                    sample.append(by_animal[a].pop(rng.randrange(len(by_animal[a]))))
        if not sample:
            continue
        rows = (len(sample) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * TILE, rows * (TILE + CAPTION)), (40, 40, 40))
        d = ImageDraw.Draw(sheet)
        for k, (animal, path, boxes, region) in enumerate(sample):
            tile = draw_tile(path, boxes, region, f)
            x, y = (k % COLS) * TILE, (k // COLS) * (TILE + CAPTION)
            sheet.paste(tile, (x + (TILE - tile.width) // 2, y))
            best = f"{boxes[0].conf:.2f}" if boxes else "-"
            d.text((x + 4, y + TILE + 4), f"{animal}  conf={best}", fill="white")
        sheet.save(OUT / f"gallery_{name}.jpg", quality=88)
        print(f"{name:10s} {len(items):5d} photos -> {OUT / f'gallery_{name}.jpg'}")


if __name__ == "__main__":
    main()
