"""Predict the animals in new photos: detect up to N animals per photo, then for
each crop predict its attributes and rank the animals of the table.

Usage:
  uv run python -m xai.infer runs/<run>/model.pt photo1.jpg photo2.jpg [--max-animals 2] [--topk 5]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import LEGS_VALUES, build_transforms, load_table
from .detection import crop_region, detect, load_detector, select_boxes
from .matching import score_animals
from .model import AttributeNet

ROOT = Path(__file__).resolve().parent.parent


class Predictor:
    def __init__(self, checkpoint, device=None):
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.cfg = ck["config"]
        self.table = load_table(ROOT, self.cfg)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = AttributeNet(self.cfg["model"]["backbone"], len(ck["attributes"]), pretrained=False)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.device).eval()
        d = self.model.backbone.pretrained_cfg
        self.transform = build_transforms(self.cfg["data"]["img_size"], d["mean"], d["std"], train=False)
        self.detector = load_detector()

    @torch.no_grad()
    def predict_crops(self, crops):
        x = torch.stack([self.transform(c) for c in crops]).to(self.device)
        la, ll = self.model(x)
        return torch.sigmoid(la).cpu().numpy(), torch.softmax(ll, 1).cpu().numpy()

    def __call__(self, path, max_animals=2, topk=5):
        """List of detected animals, each with its box, attributes and top-k matches."""
        f, c = self.cfg["data"]["filter"], self.cfg["data"]["crop"]
        img = Image.open(path).convert("RGB")
        boxes = select_boxes(detect(self.detector, [path])[0], f["min_conf"], max_animals)
        if not boxes:  # nothing detected: fall back to the whole photo
            regions, boxes = [(0, 0, img.width, img.height)], [None]
        else:
            regions = [crop_region(b, img.width, img.height, c["margin"], c["square"]) for b in boxes]
        if not c["enabled"] and boxes[0] is not None:
            regions = [(0, 0, img.width, img.height)]  # model trained on full photos
            boxes = boxes[:1]
        probs, legs = self.predict_crops([img.crop(r) for r in regions])
        scores = score_animals(probs, legs, self.table, self.table.animals)
        out = []
        for i, (box, region) in enumerate(zip(boxes, regions)):
            order = np.argsort(-scores[i])[:topk]
            out.append({
                "box": box, "region": region,
                "attributes": {a: float(p) for a, p in zip(self.table.attributes, probs[i])},
                "legs": LEGS_VALUES[int(legs[i].argmax())],
                "topk": [(self.table.animals[j], self.table.type_name[self.table.animals[j]],
                          float(scores[i, j])) for j in order],
            })
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--max-animals", type=int, default=2)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    pred = Predictor(args.checkpoint)
    for path in args.images:
        print(f"\n{path}")
        for k, det in enumerate(pred(path, args.max_animals, args.topk)):
            conf = f"conf={det['box'].conf:.2f}" if det["box"] else "no detection, whole photo"
            on = [a for a, p in det["attributes"].items() if p > 0.5]
            print(f"  animal {k + 1} ({conf}) legs={det['legs']} attributes: {', '.join(on)}")
            for name, cls, s in det["topk"]:
                print(f"     {name:12s} {cls:13s} {s:8.1f}")


if __name__ == "__main__":
    main()
