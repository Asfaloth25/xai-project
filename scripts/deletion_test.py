"""Faithfulness of saliency methods: deletion and insertion tests (as in RISE,
Petsiuk et al. 2018).

For (photo, attribute) pairs the model predicts correctly as present:
- deletion:  replace the top f% most salient pixels with a heavily blurred copy
             of the photo; a faithful map makes the attribute probability DROP fast.
- insertion: start from the blurred photo and restore the top f% pixels; a faithful
             map makes the probability RISE fast.
Scores (relative to the original probability, f in [0, 0.5]):
  deletion AUC  - lower is better;  insertion AUC - higher is better.

Methods: see xai/explainers.py (Grad-CAM layer4/layer3, Grad-CAM++, Integrated
Gradients, RISE, random baseline).

Outputs in runs/<run>/saliency/faithfulness_<split>/: pairs.csv, summary.txt, curves.png

Usage:
  uv run python scripts/deletion_test.py runs/<run> [--split val_unseen] [--n-images 100]
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import build_transforms, index_images, load_table  # noqa: E402
from xai.explainers import Explainers  # noqa: E402
from xai.saliency import attribute_group  # noqa: E402

FRACS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
METHODS = ["gradcam_l4", "gradcam_l3", "gradcampp_l4", "ig", "rise", "random"]
NAMES = {"gradcam_l4": "Grad-CAM layer4", "gradcam_l3": "Grad-CAM layer3", "gradcampp_l4": "Grad-CAM++ layer4",
         "ig": "Integrated Gradients", "rise": "RISE", "random": "Random map"}
# dataviz reference palette, categorical slots 1-5 in fixed order; random = muted ink
COLORS = {"gradcam_l4": "#2a78d6", "gradcam_l3": "#eb6834", "gradcampp_l4": "#1baf7a",
          "ig": "#eda100", "rise": "#e87ba4", "random": "#52514e"}


def top_mask(sal, frac):
    if frac == 0:
        return torch.zeros(1, *sal.shape)
    flat = sal.ravel() + np.random.default_rng(0).uniform(0, 1e-9 * (np.abs(sal).max() + 1), sal.size)
    k = int(frac * flat.size)
    thr = np.partition(flat, -k)[-k]
    return torch.from_numpy((flat.reshape(sal.shape) >= thr).astype(np.float32))[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--split", default="val_unseen")
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--attrs-per-image", type=int, default=4)
    ap.add_argument("--rise-masks", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_dir = Path(args.run) if Path(args.run).is_absolute() else ROOT / args.run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from xai.model import AttributeNet
    ck = torch.load(run_dir / args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = AttributeNet(cfg["model"]["backbone"], len(ck["attributes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    table = load_table(ROOT, cfg)
    index = index_images(ROOT, cfg, table, report=False)
    size = cfg["data"]["img_size"]
    d = model.backbone.pretrained_cfg
    tf = build_transforms(size, d["mean"], d["std"], train=False)
    ex = Explainers(model, size, device, rise_masks=args.rise_masks, seed=args.seed)

    rng = random.Random(args.seed)
    by_animal = defaultdict(list)
    for it in index[args.split]:
        by_animal[it[1]].append(it)
    items = []
    for a in sorted(by_animal):
        rng.shuffle(by_animal[a])
        items += by_animal[a][:max(args.n_images // len(by_animal), 1)]
    rng.shuffle(items)
    items = items[:args.n_images]
    print(f"{run_dir.name}: {len(items)} photos, methods={METHODS}", flush=True)

    rows = []
    for n, (path, animal, region) in enumerate(items):
        img = Image.open(path).convert("RGB")
        if region:
            img = img.crop(region)
        x = tf(img)
        blurred = gaussian_blur(x, kernel_size=[51, 51], sigma=[size / 10] * 2)
        with torch.no_grad():
            p0 = torch.sigmoid(model(x[None].to(device))[0])[0].cpu().numpy()
        label = table.rows[animal][0][0]
        cand = [j for j in range(len(label)) if label[j] == 1 and p0[j] > 0.5]
        rng.shuffle(cand)
        picked, seen_g = [], set()
        for j in cand:  # one attribute per group first, then fill
            g = attribute_group(table.attributes[j])
            if g not in seen_g:
                picked.append(j)
                seen_g.add(g)
        picked += [j for j in cand if j not in picked][:max(args.attrs_per_image - len(picked), 0)]
        if not picked:
            continue
        rise = ex.rise(x, blurred)
        for j in picked:
            batch, keys = [], []
            for m in METHODS:
                sal = ex.explain(m, x, j, blurred, rise_cache=rise)
                for f in FRACS:
                    mask = top_mask(sal, f)
                    batch.append(x * (1 - mask) + blurred * mask)        # deletion
                    keys.append((m, "deletion", f))
                    batch.append(blurred * (1 - mask) + x * mask)        # insertion
                    keys.append((m, "insertion", f))
            with torch.no_grad():
                p = torch.sigmoid(model(torch.stack(batch).to(device))[0])[:, j].cpu().numpy()
            for (m, test, f), pv in zip(keys, p):
                rows.append(dict(animal=animal, file=path.name, attribute=table.attributes[j],
                                 group=attribute_group(table.attributes[j]), method=m, test=test, frac=f,
                                 rel=round(float(pv / p0[j]), 4)))
        if (n + 1) % 20 == 0:
            print(f"  {n + 1}/{len(items)} photos", flush=True)

    out = run_dir / "saliency" / f"faithfulness_{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    curve, auc, per_pair = defaultdict(list), defaultdict(list), defaultdict(dict)
    for r in rows:
        curve[(r["test"], r["method"], r["frac"])].append(r["rel"])
        per_pair[(r["file"], r["attribute"], r["method"], r["group"], r["test"])][r["frac"]] = r["rel"]
    for (file, attr, m, g, test), c in per_pair.items():
        a = float(np.trapezoid([c[f] for f in FRACS], FRACS) / FRACS[-1])
        auc[(test, m, "all")].append(a)
        auc[(test, m, g)].append(a)

    def ci(v):
        v = np.array(v)
        bs = np.random.default_rng(0).choice(v, (2000, len(v))).mean(1)
        return f"{v.mean():.3f} [{np.percentile(bs, 2.5):.3f},{np.percentile(bs, 97.5):.3f}]"
    n_pairs = len(auc[("deletion", "random", "all")])
    lines = [f"run={run_dir.name} split={args.split} photos={len(items)} pairs={n_pairs} rise_masks={args.rise_masks}",
             "AUC of p(f)/p(0) for f in [0, 0.5]. Deletion: lower = more faithful. Insertion: higher = more faithful.",
             "mean [95% bootstrap CI]", ""]
    for test in ["deletion", "insertion"]:
        lines.append(f"{test.upper()}  ({'lower' if test == 'deletion' else 'higher'} is better)")
        order = sorted(METHODS, key=lambda m: np.mean(auc[(test, m, "all")]), reverse=test == "insertion")
        for m in order:
            groups = "  ".join(f"{g}={np.mean(auc[(test, m, g)]):.3f}"
                               for g in ["visual", "context", "nonvisual"] if auc[(test, m, g)])
            lines.append(f"  {NAMES[m]:22s} all={ci(auc[(test, m, 'all')])}   {groups}")
        lines.append("")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=150, sharey=True)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, test in zip(axes, ["deletion", "insertion"]):
        ax.set_facecolor("#fcfcfb")
        for m in METHODS:
            ys = [np.mean(curve[(test, m, f)]) for f in FRACS]
            ax.plot([100 * f for f in FRACS], ys, color=COLORS[m], lw=2, ls="--" if m == "random" else "-",
                    marker="o", ms=4, label=NAMES[m])
        ax.set_title(f"{test.capitalize()} ({'lower' if test == 'deletion' else 'higher'} = more faithful)",
                     fontsize=9, loc="left", color="#0b0b0b")
        ax.set_xlabel(f"pixels {'deleted' if test == 'deletion' else 'restored'} (most salient first), %",
                      fontsize=8, color="#52514e")
        ax.grid(axis="y", color="#e4e3df", lw=0.6)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        for s in ["left", "bottom"]:
            ax.spines[s].set_color("#c3c2b7")
        ax.tick_params(labelsize=7, colors="#52514e")
    axes[0].set_ylabel("attribute probability\n(relative to original)", fontsize=8, color="#52514e")
    axes[1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle(run_dir.name.rsplit("_", 1)[0], fontsize=9, x=0.01, ha="left", color="#52514e")
    fig.tight_layout()
    fig.savefig(out / "curves.png")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
