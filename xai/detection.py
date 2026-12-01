"""Shared logic for detections: picking the photo's main animal and cropping.

Used both by the training dataset (crop the observation's subject) and by
inference (crop up to N animals per photo).
"""
import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "yolov8l-worldv2.pt"
# Same generic vocabulary for every image: never the photo's own animal name.
VOCAB = ["animal", "mammal", "bird", "fish", "insect", "reptile", "snake", "amphibian",
         "frog", "crab", "shellfish", "seashell", "jellyfish", "starfish", "worm", "mollusc"]


def load_detector():
    from ultralytics import YOLOWorld
    model = YOLOWorld(str(WEIGHTS))
    model.set_classes(VOCAB)
    return model


def detect(model, paths, conf=0.05, max_det=10):
    """Run YOLO-World; returns, per image, a list of Box sorted by score."""
    out = []
    # agnostic NMS: overlapping "bird" / "animal" boxes are the same object.
    for r in model.predict([str(p) for p in paths], conf=conf, max_det=max_det,
                           agnostic_nms=True, verbose=False):
        boxes = [Box(float(s), *(float(v) for v in xy), r.names[int(c)])
                 for c, s, xy in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
        out.append(sorted(boxes, key=lambda b: b.score, reverse=True))
    return out


@dataclass
class Box:
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float
    label: str = ""

    @property
    def area(self):
        return max(self.x2 - self.x1, 0) * max(self.y2 - self.y1, 0)

    @property
    def score(self):
        # The observation's subject is usually both confident and large; sqrt(area)
        # stops huge low-confidence boxes (whole scenery) from winning.
        return self.conf * self.area ** 0.5


def load_detections(path):
    """(animal, file) -> list of Box sorted by score (best first); [] if none."""
    dets = defaultdict(list)
    for r in csv.DictReader(open(path)):
        key = (r["animal_name"], r["file"])
        dets.setdefault(key, [])
        if int(r["det"]) >= 0:
            dets[key].append(Box(float(r["conf"]), float(r["x1"]), float(r["y1"]),
                                 float(r["x2"]), float(r["y2"]), r["label"]))
    for boxes in dets.values():
        boxes.sort(key=lambda b: b.score, reverse=True)
    return dict(dets)


def select_boxes(boxes, min_conf=0.1, max_n=1):
    """Best-scoring boxes above min_conf (at most max_n)."""
    return [b for b in boxes if b.conf >= min_conf][:max_n]


def crop_region(box, img_w, img_h, margin=0.15, square=True):
    """Pixel crop (left, top, right, bottom): box enlarged by `margin` on each side,
    optionally squared around its center, clamped to the image."""
    x1, y1, x2, y2 = box.x1 * img_w, box.y1 * img_h, box.x2 * img_w, box.y2 * img_h
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = w * (1 + 2 * margin), h * (1 + 2 * margin)
    if square:
        w = h = max(w, h)
    left, right = max(0, cx - w / 2), min(img_w, cx + w / 2)
    top, bottom = max(0, cy - h / 2), min(img_h, cy + h / 2)
    return int(left), int(top), int(round(right)), int(round(bottom))
