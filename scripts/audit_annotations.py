"""Audit the attribute table with the model itself (leave-animals-out).

Labels are per animal, so a model trained on penguin photos labelled orange=0
just learns "penguin -> orange=0" and would reproduce any table error. Here each
animal is predicted by a model that NEVER saw it: the pool (train + val_unseen
animals; test_unseen is never touched) is split into K folds of animals, and for
each fold a model is trained on the other folds and predicts the held-out ones.

Per (animal, attribute) we compare the mean predicted probability over the
animal's photos with the table. Strong, consistent disagreement is flagged:
  possible_missing  : table 0, mean p >= HI and >= HI of its photos above 0.5
  possible_wrong    : table 1, mean p <= LO and <= LO of its photos above 0.5
An attribute is only judged if the fold's training animals include >= 2 positive
animals (otherwise the model cannot know that attribute: "untestable").
For the top flags, a sheet with RISE maps on a few photos helps tell "the photo
really shows it" from "the model looks at the background".

Outputs in runs/audit_<timestamp>/:
  animal_attribute.csv  every (animal, attribute): label, mean_p, frac_pos, testable
  flags.csv             flagged pairs, ranked, with an empty `decision` column for review
  sheets/*.jpg          RISE maps for the top flags
  status.json           progress (python -m xai.status)

Usage:
  uv run python scripts/audit_annotations.py [--folds 8] [--epochs 6] [--config configs/base.yaml]
  uv run python scripts/audit_annotations.py --resume runs/audit_<timestamp>   # after an interruption
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.config import load_config  # noqa: E402
from xai.data import AnimalImages, build_transforms, index_images, load_table  # noqa: E402
from xai.explainers import Explainers  # noqa: E402
from xai.model import AttributeNet  # noqa: E402
from xai.saliency import attribute_group  # noqa: E402
from xai.train import Status, predict, set_seed  # noqa: E402

HI, LO = 0.6, 0.3


def make_folds(animals, table, k, seed):
    """Stratified by Zoo class: each fold gets a mix of mammals, birds, fish..."""
    by_cls = defaultdict(list)
    for a in animals:
        by_cls[table.type_name[a]].append(a)
    rng = random.Random(seed)
    folds, i = [[] for _ in range(k)], 0
    for cls in sorted(by_cls):
        xs = sorted(by_cls[cls])
        rng.shuffle(xs)
        for a in xs:
            folds[i % k].append(a)
            i += 1
    return folds


def fit(cfg, table, items, epochs, device, status, fold_info):
    model = AttributeNet(cfg["model"]["backbone"], len(table.attributes), cfg["model"]["pretrained"]).to(device)
    d = model.backbone.pretrained_cfg
    tf = build_transforms(cfg["data"]["img_size"], d["mean"], d["std"], train=True)
    # "fork" workers start in <1 s; Python 3.14's default (forkserver) re-imports this
    # script per worker (~14 s each). Workers only decode images, they never touch CUDA.
    dl = DataLoader(AnimalImages(items, table, tf), batch_size=cfg["train"]["batch_size"], shuffle=True,
                    num_workers=cfg["data"]["num_workers"], pin_memory=True, drop_last=True,
                    multiprocessing_context="fork")
    y = np.stack([table.rows[a][0][0] for _, a, _ in items])
    p = y.mean(0).clip(1e-3, 1 - 1e-3)
    pos_weight = torch.tensor((1 - p) / p, dtype=torch.float32, device=device).clamp(max=20)
    opt = torch.optim.AdamW(model.param_groups(cfg["train"]["lr_backbone"], cfg["train"]["lr_head"]),
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=epochs * len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    for ep in range(epochs):
        model.train()
        t_ep = time.time()
        for step, (x, yy, legs, _) in enumerate(dl):
            if step % 20 == 0:
                print(f"    step {step}/{len(dl)} {time.time() - t_ep:.0f}s "
                      f"gpu_mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
            x, yy, legs = x.to(device, non_blocking=True), yy.to(device), legs.to(device)
            with torch.autocast(device.type):
                la, ll = model(x)
                loss = (F.binary_cross_entropy_with_logits(la.float(), yy, pos_weight=pos_weight)
                        + F.cross_entropy(ll.float(), legs))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        done = fold_info["fold"] * epochs + ep + 1
        el = time.time() - fold_info["t0"]
        status.update(epoch=done, step=done, loss=float(loss.item()), elapsed_s=el,
                      eta_s=el / done * (fold_info["total"] - done))
        print(f"  fold {fold_info['fold'] + 1} epoch {ep + 1}/{epochs} loss={loss.item():.4f}", flush=True)
    return model.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--folds", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--top-sheets", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-folds", type=int, help="only run the first N folds (smoke test)")
    ap.add_argument("--resume", help="runs/audit_<timestamp> of an interrupted audit: reuse its fold "
                                     "models/predictions and train only the missing folds")
    ap.add_argument("--batch-size", type=int, default=32,
                    help="smaller than training (64): fits when other apps use part of the GPU")
    args = ap.parse_args()

    cfg = load_config(args.config, ROOT)
    cfg["train"]["batch_size"] = args.batch_size
    set_seed(args.seed)
    device = torch.device("cuda")
    table = load_table(ROOT, cfg)
    index = index_images(ROOT, cfg, table, report=False)
    # Pool: every photo of every non-test animal (train/val_seen images of train animals + val_unseen).
    pool = [it for s in ("train", "val_seen", "val_unseen") for it in index[s]]
    pool_animals = sorted({a for _, a, _ in pool})
    assert not any(table.animal_split[a] == "test_unseen" for a in pool_animals)
    folds = make_folds(pool_animals, table, args.folds, args.seed)
    run_folds = folds[:args.limit_folds] if args.limit_folds else folds

    if args.resume:
        out = Path(args.resume) if Path(args.resume).is_absolute() else ROOT / args.resume
        saved = json.load(open(out / "audit_config.json"))
        if saved["folds"] != folds:
            sys.exit("folds differ from the interrupted run (different --folds/--seed or data); not resuming")
        args.epochs = saved["epochs"]
    else:
        out = ROOT / "runs" / f"audit_{time.strftime('%Y%m%d-%H%M%S')}"
        (out / "sheets").mkdir(parents=True)
        json.dump({"config": cfg, "folds": folds, "epochs": args.epochs},
                  open(out / "audit_config.json", "w"), indent=1)
    to_train = [f for f in range(len(run_folds)) if not (out / f"fold{f + 1}.pt").exists()]
    total = max(len(to_train) * args.epochs, 1)
    status = Status(out / "status.json", run=out.name, config=args.config)
    status.update(state="running", epochs=total, steps_total=total,
                  images={"pool": len(pool), "animals": len(pool_animals), "folds": len(run_folds)},
                  device=torch.cuda.get_device_name(0))
    t0 = time.time()

    pred = {}            # (animal, file) -> probs (A,)
    fold_of = {}
    trainable = {}       # fold -> set of attributes with >= 2 positive training animals
    for f, held in enumerate(run_folds):
        held_set = set(held)
        train_items = [it for it in pool if it[1] not in held_set]
        test_items = [it for it in pool if it[1] in held_set]
        tr_animals = sorted({a for _, a, _ in train_items})
        pos_counts = np.stack([table.rows[a][0][0] for a in tr_animals]).sum(0)
        trainable[f] = {table.attributes[j] for j in range(len(table.attributes)) if pos_counts[j] >= 2}
        print(f"fold {f + 1}/{len(run_folds)}: held out {held} ({len(test_items)} photos)", flush=True)
        pred_file, model_file = out / f"fold{f + 1}_pred.npz", out / f"fold{f + 1}.pt"
        if pred_file.exists():  # resumed: predictions already on disk
            p = np.load(pred_file)["p"]
            print("  predictions loaded from disk", flush=True)
        else:
            if model_file.exists():  # resumed: model trained, predictions lost
                ck = torch.load(model_file, map_location="cpu", weights_only=False)
                model = AttributeNet(cfg["model"]["backbone"], len(table.attributes), pretrained=False)
                model.load_state_dict(ck["model"])
                model.to(device).eval()
                print("  model loaded from disk", flush=True)
            else:
                done_before = to_train.index(f)
                model = fit(cfg, table, train_items, args.epochs, device, status,
                            dict(fold=done_before, t0=t0, total=total))
                torch.save({"model": model.state_dict(), "attributes": table.attributes, "config": cfg,
                            "held_out": held}, model_file)
            d = model.backbone.pretrained_cfg
            tf = build_transforms(cfg["data"]["img_size"], d["mean"], d["std"], train=False)
            dl = DataLoader(AnimalImages(test_items, table, tf), batch_size=64, num_workers=8,
                            multiprocessing_context="fork")
            p, _, _, _ = predict(model, dl, device, True)
            np.savez(pred_file, p=p, files=[it[0].name for it in test_items])
            del model
            torch.cuda.empty_cache()
        for (path, animal, _), pv in zip(test_items, p):
            pred[(animal, path.name)] = pv
            fold_of[animal] = f

    # Aggregate per (animal, attribute).
    by_animal = defaultdict(list)
    for (animal, fn), pv in pred.items():
        by_animal[animal].append(pv)
    rows = []
    for animal in sorted(by_animal):
        P = np.stack(by_animal[animal])
        label = table.rows[animal][0][0]
        for j, attr in enumerate(table.attributes):
            mean_p, frac = float(P[:, j].mean()), float((P[:, j] > 0.5).mean())
            testable = attr in trainable[fold_of[animal]]
            flag = ""
            if testable and label[j] == 0 and mean_p >= HI and frac >= HI:
                flag = "possible_missing"
            elif testable and label[j] == 1 and mean_p <= LO and frac <= LO:
                flag = "possible_wrong"
            rows.append(dict(animal=animal, type=table.type_name[animal], attribute=attr,
                             group=attribute_group(attr), label=int(label[j]), mean_p=round(mean_p, 3),
                             frac_pos=round(frac, 3), n_photos=len(P), testable=int(testable), flag=flag))
    with open(out / "animal_attribute.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    flags = sorted((r for r in rows if r["flag"]), key=lambda r: -abs(r["mean_p"] - r["label"]))
    with open(out / "flags.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + ["decision", "comment"])
        w.writeheader()
        for r in flags:
            w.writerow(dict(r, decision="", comment=""))

    # Summary.
    tested = [r for r in rows if r["testable"]]
    acc = np.mean([(r["mean_p"] > 0.5) == bool(r["label"]) for r in tested])
    lines = [f"{out.name}: {len(by_animal)} animals audited, {len(tested)} testable (animal, attribute) pairs",
             f"agreement with the table (mean p > 0.5 vs label): {acc:.1%}",
             f"flags: {len(flags)}  (possible_missing={sum(r['flag'] == 'possible_missing' for r in flags)}, "
             f"possible_wrong={sum(r['flag'] == 'possible_wrong' for r in flags)})", ""]
    by_attr = defaultdict(int)
    for r in flags:
        by_attr[r["attribute"]] += 1
    lines.append("flags per attribute: " + ", ".join(f"{a}={n}" for a, n in sorted(by_attr.items(), key=lambda kv: -kv[1])))
    lines.append("")
    for r in flags[:40]:
        lines.append(f"  {r['flag']:16s} {r['animal']:10s} {r['attribute']:10s} table={r['label']} "
                     f"mean_p={r['mean_p']:.2f} frac={r['frac_pos']:.2f} ({r['group']})")
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)

    # RISE sheets for the top flags, using the model that did not see the animal.
    size = cfg["data"]["img_size"]
    rgb_tf = T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size)])
    models = {}
    items_by_animal = defaultdict(list)
    for it in pool:
        items_by_animal[it[1]].append(it)
    for r in flags[:args.top_sheets]:
        animal, attr = r["animal"], r["attribute"]
        f = fold_of[animal]
        if f not in models:
            ck = torch.load(out / f"fold{f + 1}.pt", map_location="cpu", weights_only=False)
            m = AttributeNet(cfg["model"]["backbone"], len(table.attributes), pretrained=False)
            m.load_state_dict(ck["model"])
            models = {f: m.to(device).eval()}  # keep one in memory
        model = models[f]
        d = model.backbone.pretrained_cfg
        tf = build_transforms(size, d["mean"], d["std"], train=False)
        ex = Explainers(model, size, device, rise_masks=500)
        j = table.attributes.index(attr)
        cand = sorted(items_by_animal[animal], key=lambda it: -pred[(animal, it[0].name)][j]
                      if r["flag"] == "possible_missing" else pred[(animal, it[0].name)][j])[:4]
        fig, axes = plt.subplots(2, len(cand), figsize=(2.3 * len(cand), 4.8), squeeze=False)
        for c, (path, _, region) in enumerate(cand):
            img = Image.open(path).convert("RGB")
            if region:
                img = img.crop(region)
            x = tf(img)
            blurred = T.functional.gaussian_blur(x, kernel_size=[51, 51], sigma=[size / 10] * 2)
            sal = ex.rise(x, blurred)[j]
            rgb = np.asarray(rgb_tf(img), dtype=np.float32) / 255
            axes[0, c].imshow(rgb)
            axes[0, c].set_title(f"p({attr})={pred[(animal, path.name)][j]:.2f}", fontsize=8)
            axes[1, c].imshow(rgb)
            axes[1, c].imshow(sal, cmap="jet", alpha=0.45)
            axes[1, c].set_title("RISE", fontsize=7)
            for ax in axes[:, c]:
                ax.axis("off")
        fig.suptitle(f"{animal}: {attr}  table={r['label']}  mean p={r['mean_p']:.2f}  ({r['flag']})", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "sheets" / f"{animal}__{attr}.jpg", dpi=100)
        plt.close(fig)
    status.update(state="finished", eta_s=0, elapsed_s=time.time() - t0)
    print(f"written to {out}", flush=True)


if __name__ == "__main__":
    main()
