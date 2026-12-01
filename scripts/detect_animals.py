"""Detect animals in every downloaded photo with YOLO-World and store ALL boxes.

The same generic vocabulary (xai.detection.VOCAB) is used for every image, never
the photo's own animal name, so train and unseen animals are preprocessed identically.

Output: data/processed/detections.csv, one row per box:
  animal_name, file, img_w, img_h, gray, det, label, conf, x1, y1, x2, y2
  (coords normalized 0-1; gray=1 for black-and-white photos such as IR camera traps)
Images with no box get a single row with det=-1. Re-running resumes; delete the
CSV to recompute everything (e.g. after changing the vocabulary).

Usage:
  uv run python scripts/detect_animals.py
  uv run python scripts/detect_animals.py --animals duck lion
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.detection import detect, load_detector  # noqa: E402

IMAGES = ROOT / "data" / "images"
OUT = ROOT / "data" / "processed" / "detections.csv"
FIELDS = ["animal_name", "file", "img_w", "img_h", "gray", "det", "label", "conf",
          "x1", "y1", "x2", "y2"]
GRAY_P99 = 10.0


def is_grayscale(img):
    """True black-and-white photos (IR camera traps) have no colored pixel at all:
    the 99th percentile of |R-G|+|G-B| is <= ~5. Color photos of gray subjects on
    neutral backgrounds (silver fish on a tray, dove against the sky) still have
    some colored region (p99 >= ~17), whereas a mean-based test drops them."""
    a = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    diff = np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])
    return int(np.percentile(diff, 99) < GRAY_P99)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", nargs="*")
    ap.add_argument("--conf", type=float, default=0.05, help="keep boxes above this score")
    ap.add_argument("--max-det", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    done = set()
    if OUT.exists():
        done = {(r["animal_name"], r["file"]) for r in csv.DictReader(open(OUT))}
    todo = []
    for meta in sorted(IMAGES.glob("*/meta.csv")):
        animal = meta.parent.name
        if args.animals and animal not in args.animals:
            continue
        for m in csv.DictReader(open(meta)):
            if (animal, m["file"]) not in done and (meta.parent / m["file"]).exists():
                todo.append((animal, m["file"]))
    print(f"{len(todo)} images to process ({len(done)} already done)")
    if not todo:
        return

    model = load_detector()
    new_file = not OUT.exists()
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for i in tqdm(range(0, len(todo), args.batch)):
            batch = todo[i:i + args.batch]
            paths = [IMAGES / a / fn for a, fn in batch]
            for (animal, fn), path, boxes in zip(batch, paths, detect(model, paths, args.conf, args.max_det)):
                img = Image.open(path)
                base = dict(animal_name=animal, file=fn, img_w=img.width, img_h=img.height,
                            gray=is_grayscale(img))
                if not boxes:
                    w.writerow(dict(base, det=-1, label="", conf=0, x1=0, y1=0, x2=1, y2=1))
                for k, b in enumerate(boxes):
                    w.writerow(dict(base, det=k, label=b.label, conf=round(b.conf, 4),
                                    x1=round(b.x1, 4), y1=round(b.y1, 4),
                                    x2=round(b.x2, 4), y2=round(b.y2, 4)))
            f.flush()


if __name__ == "__main__":
    main()
