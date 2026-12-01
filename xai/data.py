"""Attribute table, animal/image splits and the image dataset."""
import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .detection import crop_region, load_detections, select_boxes

ZOO_BINARY = ["hair", "feathers", "eggs", "milk", "airborne", "aquatic", "predator",
              "toothed", "backbone", "breathes", "venomous", "fins", "tail",
              "domestic", "catsize"]
ZOO_VISUAL = ["hair", "feathers", "fins", "tail"]
LEGS_VALUES = ["0", "2", "4", "5", "6", "8"]
SPLITS = ["train", "val_seen", "val_unseen", "test_unseen"]


@dataclass
class Table:
    attributes: list          # binary target names, in model output order
    animals: list             # sorted unique animal names
    rows: dict                # animal -> list of (binary vector, legs index); frog has 2 rows
    type_name: dict           # animal -> Zoo class name
    animal_split: dict        # animal -> train / val_unseen / test_unseen


def load_table(root, cfg):
    rows = list(csv.DictReader(open(root / cfg["data"]["table"])))
    cols = list(rows[0].keys())
    added = cols[cols.index("catsize") + 1:cols.index("type")]
    if cfg["targets"] == "all":
        attributes = ZOO_BINARY + added
    elif cfg["targets"] == "visual":
        attributes = ZOO_VISUAL + added
    else:
        raise ValueError(f"unknown targets: {cfg['targets']}")

    by_animal, type_name = {}, {}
    for r in rows:
        vec = np.array([float(r[a]) for a in attributes], dtype=np.float32)
        by_animal.setdefault(r["animal_name"], []).append((vec, LEGS_VALUES.index(r["legs"])))
        type_name[r["animal_name"]] = r["type_name"]
    split = {r["animal_name"]: r["split"]
             for r in csv.DictReader(open(root / cfg["data"]["animal_splits"]))}
    animals = sorted(by_animal)
    if set(animals) != set(split):
        raise ValueError("animal_splits.csv does not match the table; regenerate it")
    return Table(attributes, animals, by_animal, type_name, split)


def image_split(animal_split, photo_id, val_seen_frac):
    """Deterministic image-level split: stable across runs and machines."""
    if animal_split != "train":
        return animal_split
    h = int(hashlib.md5(str(photo_id).encode()).hexdigest(), 16) % 10_000
    return "val_seen" if h < val_seen_frac * 10_000 else "train"


def load_gray_flags(path):
    return {(r["animal_name"], r["file"]): r["gray"] == "1" for r in csv.DictReader(open(path))}


def filter_image(path, boxes, is_gray, f, c):
    """(reason, region): reason is None if the photo is kept, else why it is dropped
    ('not_detected_yet', 'grayscale', 'no_animal', 'tiny'). region = crop of the main box."""
    if boxes is None:
        return "not_detected_yet", None
    if f["drop_grayscale"] and is_gray:
        return "grayscale", None
    sel = select_boxes(boxes, f["min_conf"])
    if not sel:
        return "no_animal", None
    with Image.open(path) as im:
        region = crop_region(sel[0], im.width, im.height, c["margin"], c["square"])
    if min(region[2] - region[0], region[3] - region[1]) < f["min_crop_px"]:
        return "tiny", region
    return None, region


def index_images(root, cfg, table, report=True):
    """Items (path, animal, crop region or None) per split, after the detection filter."""
    dcfg = cfg["data"]
    images = root / dcfg["images"]
    dets = load_detections(root / dcfg["detections"])
    gray = load_gray_flags(root / dcfg["detections"])
    f, c = dcfg["filter"], dcfg["crop"]
    index = {s: [] for s in SPLITS}
    dropped = Counter()
    for animal in table.animals:
        meta = images / animal / "meta.csv"
        if not meta.exists():
            continue
        for m in csv.DictReader(open(meta)):
            path, key = images / animal / m["file"], (animal, m["file"])
            if not path.exists():
                continue
            reason, region = filter_image(path, dets.get(key), gray.get(key), f, c)
            if reason:
                dropped[reason] += 1
                continue
            s = image_split(table.animal_split[animal], m["photo_id"], dcfg["val_seen_frac"])
            index[s].append((path, animal, region if c["enabled"] else None))
    if report:
        print("dropped images:", dict(dropped))
    return index


def build_transforms(img_size, mean, std, train):
    # No color jitter: colors are prediction targets.
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return T.Compose([
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


class AnimalImages(Dataset):
    def __init__(self, items, table, transform):
        self.items, self.table, self.transform = items, table, transform
        self.animal_idx = {a: i for i, a in enumerate(table.animals)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, animal, region = self.items[i]
        img = Image.open(path).convert("RGB")
        if region is not None:
            img = img.crop(region)
        img = self.transform(img)
        # Visual targets are identical across an animal's rows (only frog has 2 rows,
        # differing in `venomous`); use the first row as the training target.
        vec, legs = self.table.rows[animal][0]
        return img, torch.from_numpy(vec), legs, self.animal_idx[animal]
