"""Compare ways of turning predicted attributes into an animal ranking, without
retraining. Everything that is fitted (calibration, reliability) uses val_seen
(known animals only); results are reported on val_unseen.

Variants:
  actual            log-likelihood of the table row under the predicted probabilities
  rarity            each attribute weighted by -log(fraction of animals that have it)
  calibrated        per-attribute Platt scaling fitted on val_seen (undoes pos_weight inflation)
  reliability       each attribute weighted by its val_seen Gini (2*AUC - 1)
  calib+reliab      both
  calib+rarity      both

Predictions are cached in runs/<run>/preds_<split>.npz.

Usage: uv run python scripts/matching_variants.py runs/<run> [runs/<run2> ...]
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import AnimalImages, build_transforms, index_images, load_table  # noqa: E402
from xai.matching import score_animals, topk_accuracy  # noqa: E402
from xai.model import AttributeNet  # noqa: E402
from xai.train import predict  # noqa: E402

EPS = 1e-4


def get_preds(run_dir, split):
    cache = run_dir / f"preds_{split}.npz"
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    table = load_table(ROOT, cfg)
    if not cache.exists():
        index = index_images(ROOT, cfg, table, report=False)
        model = AttributeNet(cfg["model"]["backbone"], len(ck["attributes"]), pretrained=False)
        model.load_state_dict(ck["model"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        d = model.backbone.pretrained_cfg
        tf = build_transforms(cfg["data"]["img_size"], d["mean"], d["std"], train=False)
        dl = DataLoader(AnimalImages(index[split], table, tf), batch_size=128, num_workers=8)
        p, l, y, a = predict(model, dl, device, True)
        np.savez(cache, p=p, l=l, y=y, a=a)
    z = np.load(cache)
    return table, z["p"], z["l"], z["y"], z["a"]


def platt(p_seen, y_seen):
    """Per-attribute logistic calibration on the logit; identity if not fittable."""
    logit = np.log(np.clip(p_seen, EPS, 1 - EPS) / np.clip(1 - p_seen, EPS, 1))
    models = []
    for j in range(p_seen.shape[1]):
        if 0 < y_seen[:, j].sum() < len(y_seen):
            m = LogisticRegression(C=100.0).fit(logit[:, [j]], y_seen[:, j])
            models.append((float(m.coef_[0, 0]), float(m.intercept_[0])))
        else:
            models.append((1.0, 0.0))
    return models


def apply_platt(p, models):
    logit = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1))
    out = np.empty_like(p)
    for j, (a, b) in enumerate(models):
        out[:, j] = 1 / (1 + np.exp(-(a * logit[:, j] + b)))
    return out


def evaluate(p, l, a_idx, table, weights=None):
    true = [table.animals[i] for i in a_idx]
    split_animals = sorted(set(true))
    pos = {x: i for i, x in enumerate(split_animals)}
    s_split = score_animals(p, l, table, split_animals, weights)
    s_all = score_animals(p, l, table, table.animals, weights)
    best = [table.animals[i] for i in s_all.argmax(1)]
    return dict(top1_split=topk_accuracy(s_split, [pos[t] for t in true], [1])[1],
                top5_split=topk_accuracy(s_split, [pos[t] for t in true], [5])[5],
                top1_all=topk_accuracy(s_all, a_idx, [1])[1],
                class_acc=float(np.mean([table.type_name[b] == table.type_name[t] for b, t in zip(best, true)])))


def main():
    rows = []
    for run in sys.argv[1:]:
        run_dir = Path(run) if Path(run).is_absolute() else ROOT / run
        table, ps, ls, ys, _ = get_preds(run_dir, "val_seen")
        _, pu, lu, yu, au = get_preds(run_dir, "val_unseen")

        freq = np.stack([table.rows[a][0][0] for a in table.animals]).mean(0).clip(1 / 100, 1)
        rarity = -np.log(freq)
        rarity = rarity / rarity.mean()
        gini = np.array([max(2 * roc_auc_score(ys[:, j], ps[:, j]) - 1, 0.0)
                         if 0 < ys[:, j].sum() < len(ys) else 0.5 for j in range(ys.shape[1])])
        reliab = gini / gini.mean()
        cal = platt(ps, ys)
        pu_cal = apply_platt(pu, cal)

        variants = {
            "actual": (pu, None), "rarity": (pu, rarity), "calibrated": (pu_cal, None),
            "reliability": (pu, reliab), "calib+reliab": (pu_cal, reliab), "calib+rarity": (pu_cal, rarity),
        }
        print(f"\n=== {run_dir.name}  (val_unseen: {len(yu)} photos, 15 animals; chance top-1 = 6.7%)")
        print(f"  {'variant':14s} {'top1/15':>8s} {'top5/15':>8s} {'top1/99':>8s} {'class':>6s}")
        for name, (p, w) in variants.items():
            r = evaluate(p, lu, au, table, w)
            rows.append(dict(run=run_dir.name, variant=name, **{k: round(v, 4) for k, v in r.items()}))
            print(f"  {name:14s} {r['top1_split']:8.3f} {r['top5_split']:8.3f} {r['top1_all']:8.3f} {r['class_acc']:6.3f}")
        # How inflated are rare attributes? mean predicted p on photos WITHOUT the attribute.
        rare = np.argsort(freq)[:8]
        infl = ", ".join(f"{table.attributes[j]} {pu[yu[:, j] == 0, j].mean():.2f}->{pu_cal[yu[:, j] == 0, j].mean():.2f}"
                         for j in rare if (yu[:, j] == 0).any())
        print(f"  rare attributes, mean p on photos without them (raw->calibrated): {infl}")

    out = ROOT / "runs" / "matching_variants.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
