"""Grad-CAM report for a trained run:

1. Quantitative: for every (photo, attribute) the model predicts correctly as
   present, how concentrated is the saliency on the animal? (inside-box ratio,
   see xai/saliency.py). Summarized per attribute and per group
   (visual / context / nonvisual).
2. Qualitative: example sheets with the photo and the maps of its top attributes.

With `--method rise` the maps are RISE (xai/explainers.py, blurred baseline as in
deletion_test.py), keeping only positive evidence; outputs then go to <split>_rise/.

Outputs in runs/<run>/saliency/<split>[_layer3|_rise]/: inside_box.csv, summary.txt, examples/*.jpg, overview.jpg

Usage:
  uv run python scripts/saliency_report.py runs/<run> [--split val_unseen] [--n-images 400] [--examples 8]
                                                     [--layer layer3] [--method rise]
"""
import argparse
import csv
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from pytorch_grad_cam.utils.image import show_cam_on_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import build_transforms, index_images, load_table  # noqa: E402
from xai.detection import load_detections, select_boxes  # noqa: E402
from xai.model import AttributeNet  # noqa: E402
from xai.saliency import (AttributeCAM, attribute_group, box_pixels, inside_box_ratio,  # noqa: E402
                          inside_box_share, is_empty, map_similarity, pearson)


def load_run(run_dir, ckpt, device):
    ck = torch.load(run_dir / ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = AttributeNet(cfg["model"]["backbone"], len(ck["attributes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg


def sample_items(items, n, per_animal, seed):
    by = defaultdict(list)
    for it in items:
        by[it[1]].append(it)
    rng = random.Random(seed)
    out = []
    for a in sorted(by):
        rng.shuffle(by[a])
        out += by[a][:per_animal]
    rng.shuffle(out)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--split", default="val_unseen", choices=["val_seen", "val_unseen", "test_unseen"])
    ap.add_argument("--n-images", type=int, default=400)
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", default="layer4", choices=["layer3", "layer4"],
                    help="ResNet stage for Grad-CAM (layer3 = 2x finer maps)")
    ap.add_argument("--method", default="gradcam", choices=["gradcam", "rise"])
    ap.add_argument("--rise-masks", type=int, default=1000)
    args = ap.parse_args()
    run_dir = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log = lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: E731
    log(f"device={device}, loading model")
    model, cfg = load_run(run_dir, args.checkpoint, device)
    table = load_table(ROOT, cfg)
    index = index_images(ROOT, cfg, table, report=False)
    dets = load_detections(ROOT / cfg["data"]["detections"])
    size = cfg["data"]["img_size"]
    d = model.backbone.pretrained_cfg
    norm_tf = build_transforms(size, d["mean"], d["std"], train=False)
    rgb_tf = T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size)])
    if args.method == "gradcam":  # (its hooks would also store activations during RISE's forward passes)
        cam = AttributeCAM(model, args.layer)
    else:
        log("building RISE masks")
        from torchvision.transforms.functional import gaussian_blur
        from xai.explainers import Explainers
        ex = Explainers(model, size, device, rise_masks=args.rise_masks, seed=args.seed)
        rise_maps = {}

        def cam(xb, j, _chunk=None):  # noqa: F811 - same interface as AttributeCAM
            return [rise_maps[i][j].astype(np.float32) for i in _chunk]

    items = sample_items(index[args.split], args.n_images, per_animal=max(args.n_images // 15, 5), seed=args.seed)
    print(f"{run_dir.name}: {len(items)} photos from {args.split}", flush=True)

    # Load inputs, RGB views and the main box in input pixels.
    xs, rgbs, boxes = [], [], []
    for path, animal, region in items:
        img = Image.open(path).convert("RGB")
        full = (0, 0, img.width, img.height)
        reg = region or full
        crop = img.crop(reg)
        xs.append(norm_tf(crop))
        rgbs.append(np.asarray(rgb_tf(crop), dtype=np.float32) / 255)
        main = select_boxes(dets[(animal, path.name)], cfg["data"]["filter"]["min_conf"])[0]
        boxes.append(box_pixels(main, img.width, img.height, reg, size))
    log("photos loaded")
    X = torch.stack(xs)
    with torch.no_grad():
        probs = torch.cat([torch.sigmoid(model(X[i:i + 64].to(device))[0]).cpu()
                           for i in range(0, len(X), 64)]).numpy()
    labels = np.stack([table.rows[a][0][0] for _, a, _ in items])

    # 1. Inside-box ratio for true positives, batched per attribute.
    out_dir = run_dir / "saliency" / (f"{args.split}_rise" if args.method == "rise" else
                                      args.split if args.layer == "layer4" else f"{args.split}_{args.layer}")
    (out_dir / "examples").mkdir(parents=True, exist_ok=True)
    rows = []
    cams = {}  # (item, attr) -> map, reused for the examples
    log("maps per attribute")
    for j, attr in enumerate(table.attributes):
        if args.method == "rise":
            log(f"  attribute {j + 1}/{len(table.attributes)} {attr}: {len(rise_maps)} photos with RISE maps")
        sel = [i for i in range(len(items)) if labels[i, j] == 1 and probs[i, j] > 0.5]
        for k in range(0, len(sel), 32):
            chunk = sel[k:k + 32]
            if args.method == "rise":
                for i in chunk:
                    if i not in rise_maps:  # all attributes at once, positive evidence only
                        x = X[i]
                        blurred = gaussian_blur(x, kernel_size=[51, 51], sigma=[size / 10] * 2)
                        m = np.clip(ex.rise(x, blurred), 0, None)
                        m = m / np.maximum(m.max(axis=(1, 2), keepdims=True), 1e-12)
                        # half resolution, float16: 400 photos x 40 maps at full size need ~3 GB of RAM
                        m = m.reshape(m.shape[0], m.shape[1] // 2, 2, m.shape[2] // 2, 2).mean((2, 4))
                        rise_maps[i] = m.astype(np.float16)
                maps = cam(None, j, chunk)
            else:
                maps = cam(X[chunk].to(device), j)
            for i, m in zip(chunk, maps):
                cams[(i, j)] = m
                box = boxes[i] if args.method == "gradcam" else tuple(v / 2 for v in boxes[i])
                share, area = inside_box_share(m, box)
                if share is None:
                    continue
                r = inside_box_ratio(m, box)
                rows.append(dict(animal=items[i][1], file=items[i][0].name, attribute=attr,
                                 group=attribute_group(attr), prob=round(float(probs[i, j]), 3),
                                 share_inside=round(share, 3), box_area=round(area, 3),
                                 inside_box_ratio=None if r is None else round(r, 3)))
    with open(out_dir / "inside_box.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [f"run={run_dir.name} checkpoint={args.checkpoint} split={args.split} "
             f"method={args.method} layer={args.layer if args.method == 'gradcam' else '-'} "
             f"photos={len(items)}",
             "share = fraction of saliency inside the animal box; box = fraction of the input the box covers",
             "(a uniform map gives share = box). ratio = share/box (only boxes < 95% of the input).",
             "Medians [n correct-positive (photo, attribute) pairs].", ""]
    by_group, by_attr = defaultdict(list), defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
        by_attr[r["attribute"]].append(r)

    def stats(rs):
        ratios = [r["inside_box_ratio"] for r in rs if r["inside_box_ratio"] is not None]
        return (f"share={np.median([r['share_inside'] for r in rs]):.2f}  "
                f"box={np.median([r['box_area'] for r in rs]):.2f}  "
                f"ratio={np.median(ratios) if ratios else float('nan'):.2f}  [{len(rs)}]")
    for g in ["visual", "context", "nonvisual"]:
        if by_group.get(g):
            lines.append(f"group {g:10s} {stats(by_group[g])}")

    # Do different attributes of the same photo get different maps?
    sims, cross = [], []
    for i in range(len(items)):
        js = [j for (ii, j) in cams if ii == i]
        s = map_similarity([cams[(i, j)] for j in js])
        if s is not None:
            sims.append(s)
        vis = [cams[(i, j)] for j in js if attribute_group(table.attributes[j]) == "visual"]
        nonv = [cams[(i, j)] for j in js if attribute_group(table.attributes[j]) == "nonvisual"]
        for a_ in vis:
            for b_ in nonv:
                c = pearson(a_, b_)
                if c is not None:
                    cross.append(c)
    n_empty = sum(is_empty(m) for m in cams.values())
    lines.append(f"\nempty maps (all zero): {n_empty}/{len(cams)} ({n_empty / max(len(cams), 1):.0%})")
    if sims:
        lines.append(f"map similarity between attributes of the same photo (Pearson r, non-empty maps): "
                     f"median={np.median(sims):.2f} [{len(sims)} photos]; "
                     f"visual vs nonvisual pairs median={np.median(cross) if cross else float('nan'):.2f}")
    lines.append("")
    for a, rs in sorted(by_attr.items(), key=lambda kv: np.median([r["share_inside"] for r in kv[1]])):
        if len(rs) >= 5:
            lines.append(f"  {a:12s} ({attribute_group(a):9s}) {stats(rs)}")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # 2. Example sheets: up to 2 attributes per group, most confident first.
    ex_items = [i for i in range(len(items)) if any(k[0] == i for k in cams)]
    random.Random(args.seed).shuffle(ex_items)
    sheet_paths = []
    for i in ex_items[:args.examples]:
        chosen = []
        for g in ["visual", "context", "nonvisual"]:
            cand = sorted((j for (ii, j) in cams if ii == i and attribute_group(table.attributes[j]) == g),
                          key=lambda j: -probs[i, j])
            chosen += cand[:2 if g != "visual" else 3]
        animal = items[i][1]
        fig, axes = plt.subplots(1, len(chosen) + 1, figsize=(2.3 * (len(chosen) + 1), 2.6))
        axes[0].imshow(rgbs[i])
        axes[0].set_title(f"{animal}\n({table.animal_split[animal]})", fontsize=8)
        for ax, j in zip(axes[1:], chosen):
            cm = cams[(i, j)]
            if cm.shape != rgbs[i].shape[:2]:  # RISE maps are stored at half resolution
                cm = np.kron(cm, np.ones((2, 2), dtype=np.float32))
            ax.imshow(show_cam_on_image(rgbs[i], cm, use_rgb=True))
            ax.set_title(f"{table.attributes[j]} p={probs[i, j]:.2f}\n[{attribute_group(table.attributes[j])}]",
                         fontsize=7)
        x1, y1, x2, y2 = boxes[i]
        for ax in axes:
            ax.add_patch(mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", lw=1, ls="--"))
            ax.axis("off")
        fig.tight_layout()
        p = out_dir / "examples" / f"{animal}_{items[i][0].stem}.jpg"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        sheet_paths.append(p)

    if sheet_paths:  # stack the first examples into one overview image
        ims = [Image.open(p) for p in sheet_paths[:6]]
        W = max(im.width for im in ims)
        over = Image.new("RGB", (W, sum(im.height for im in ims)), "white")
        y = 0
        for im in ims:
            over.paste(im, (0, y))
            y += im.height
        over.save(out_dir / "overview.jpg", quality=88)
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
