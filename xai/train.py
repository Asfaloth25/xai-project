"""Train the attribute network and evaluate attributes + animal matching.

Usage:
  uv run python -m xai.train --config configs/base.yaml
  uv run python -m xai.train --config configs/base.yaml --epochs 1 --limit 200   # smoke test
  uv run python -m xai.train --config configs/base.yaml --final                  # also test_unseen

test_unseen (the "pocket" animals) is only evaluated with --final.

Each run writes to runs/<run_name>_<timestamp>/:
  config.yaml, metrics.json (per epoch), status.json (live progress + ETA),
  best.pt (best val_unseen attribute AUC so far), model.pt (last epoch).
Check progress with: uv run python -m xai.status
"""
import argparse
import json
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .config import load_config
from .data import AnimalImages, build_transforms, index_images, load_table
from .matching import score_animals, topk_accuracy
from .model import AttributeNet

ROOT = Path(__file__).resolve().parent.parent
STATUS_EVERY = 20  # steps


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Status:
    """Live progress file read by `python -m xai.status`."""

    def __init__(self, path, **fields):
        self.path, self.data = path, dict(fields, pid=os.getpid(), state="starting",
                                          started=time.time(), updated=time.time())
        self.write()

    def update(self, **fields):
        self.data.update(fields, updated=time.time())
        self.write()

    def write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)  # atomic: readers never see a half-written file


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    probs, legs, targets, animals = [], [], [], []
    for x, y, _, a in loader:
        with torch.autocast(device.type, enabled=amp):
            la, ll = model(x.to(device, non_blocking=True))
        probs.append(torch.sigmoid(la.float()).cpu())
        legs.append(torch.softmax(ll.float(), 1).cpu())
        targets.append(y)
        animals.append(a)
    return (torch.cat(probs).numpy(), torch.cat(legs).numpy(),
            torch.cat(targets).numpy(), torch.cat(animals).numpy())


def evaluate(name, preds, table, ks):
    probs, legs, y, a_idx = preds
    if len(y) == 0:
        return {}
    auc = {}
    for j, attr in enumerate(table.attributes):
        if 0 < y[:, j].sum() < len(y):
            auc[attr] = float(roc_auc_score(y[:, j], probs[:, j]))
    out = {"n_images": int(len(y)),
           "attr_acc": float(((probs > 0.5) == y).mean()),
           "attr_auc_mean": float(np.mean(list(auc.values()))) if auc else None,
           "attr_auc": auc}

    true_animals = [table.animals[i] for i in a_idx]
    # Generalized: rank among all animals in the table.
    s_all = score_animals(probs, legs, table, table.animals)
    out["topk_all"] = topk_accuracy(s_all, a_idx, ks)
    best = [table.animals[i] for i in s_all.argmax(1)]
    out["class_acc_all"] = float(np.mean([table.type_name[p] == table.type_name[t]
                                          for p, t in zip(best, true_animals)]))
    # Zero-shot: rank only among the animals of this split.
    split_animals = sorted(set(true_animals))
    if name != "val_seen":
        pos = {an: i for i, an in enumerate(split_animals)}
        s_split = score_animals(probs, legs, table, split_animals)
        out["topk_split"] = topk_accuracy(s_split, [pos[t] for t in true_animals], ks)
    return out


def short(m):
    """Headline numbers of one split, for logs and status."""
    if not m:
        return {}
    out = {"auc": m["attr_auc_mean"], "top1_all": m["topk_all"][1], "class_acc": m["class_acc_all"]}
    if "topk_split" in m:
        out["top1_split"] = m["topk_split"][1]
    return out


def train(args, cfg, run_dir, status):
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["train"]["amp"] and device.type == "cuda"

    table = load_table(ROOT, cfg)
    index = index_images(ROOT, cfg, table)
    if args.limit:
        rng = random.Random(0)
        index = {s: rng.sample(v, min(len(v), args.limit)) for s, v in index.items()}
    sizes = {s: len(v) for s, v in index.items()}
    print(sizes, "|", len(table.attributes), "attributes", flush=True)

    model = AttributeNet(cfg["model"]["backbone"], len(table.attributes),
                         cfg["model"]["pretrained"]).to(device)
    dcfg = model.backbone.pretrained_cfg
    mean, std, size = dcfg["mean"], dcfg["std"], cfg["data"]["img_size"]
    nw = cfg["data"]["num_workers"]

    def loader(split, is_train):
        ds = AnimalImages(index[split], table, build_transforms(size, mean, std, is_train))
        return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=is_train,
                          num_workers=nw, pin_memory=True, drop_last=is_train and len(ds) > 0,
                          persistent_workers=nw > 0)

    train_loader = loader("train", True)
    eval_splits = ["val_seen", "val_unseen"] + (["test_unseen"] if args.final else [])
    eval_loaders = {s: loader(s, False) for s in eval_splits if index[s]}
    if missing := [s for s in eval_splits if not index[s]]:
        print(f"WARNING: no images for {missing}; not evaluated")

    pos_weight = None
    if cfg["train"]["pos_weight"]:
        y = np.stack([table.rows[a][0][0] for _, a, _ in index["train"]])
        p = y.mean(0).clip(1e-3, 1 - 1e-3)
        pos_weight = torch.tensor((1 - p) / p, dtype=torch.float32, device=device).clamp(max=20)

    opt = torch.optim.AdamW(model.param_groups(cfg["train"]["lr_backbone"], cfg["train"]["lr_head"]),
                            weight_decay=cfg["train"]["weight_decay"])
    epochs = cfg["train"]["epochs"]
    steps_per_epoch = len(train_loader)
    total_steps = max(epochs * steps_per_epoch, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups], total_steps=total_steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=amp)

    status.update(state="running", images=sizes, epochs=epochs, steps_total=total_steps,
                  device=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    history, best_auc, step, t_start = [], -1.0, 0, time.time()
    epoch_times = []
    for epoch in range(epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y, legs, _ in train_loader:
            x, y, legs = x.to(device, non_blocking=True), y.to(device), legs.to(device)
            with torch.autocast(device.type, enabled=amp):
                la, ll = model(x)
                loss = (F.binary_cross_entropy_with_logits(la.float(), y, pos_weight=pos_weight)
                        + F.cross_entropy(ll.float(), legs))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(x)
            n += len(x)
            step += 1
            if step % STATUS_EVERY == 0:
                # ETA: average full-epoch time (train + eval) once known, else step time.
                elapsed = time.time() - t_start
                if epoch_times:
                    eta = np.mean(epoch_times) * (epochs - epoch) - (time.time() - t0)
                else:
                    eta = elapsed / step * (total_steps - step)
                status.update(epoch=epoch + 1, step=step, loss=total / n,
                              elapsed_s=elapsed, eta_s=max(eta, 0))

        metrics = {"epoch": epoch + 1, "train_loss": total / max(n, 1), "lr": sched.get_last_lr()[0]}
        for s, dl in eval_loaders.items():
            if s == "test_unseen" and epoch + 1 < epochs:
                continue  # pocket set: final epoch only
            metrics[s] = evaluate(s, predict(model, dl, device, amp), table, cfg["eval"]["topk"])
        epoch_times.append(time.time() - t0)
        metrics["time_s"] = epoch_times[-1]
        history.append(metrics)
        json.dump(history, open(run_dir / "metrics.json", "w"), indent=1)

        auc = (metrics.get("val_unseen") or {}).get("attr_auc_mean")
        if auc is not None and auc > best_auc:
            best_auc = auc
            torch.save({"model": model.state_dict(), "attributes": table.attributes, "config": cfg,
                        "epoch": epoch + 1}, run_dir / "best.pt")

        heads = {s: short(m) for s, m in metrics.items() if isinstance(m, dict)}
        status.update(epoch=epoch + 1, step=step, loss=metrics["train_loss"],
                      elapsed_s=time.time() - t_start,
                      eta_s=float(np.mean(epoch_times) * (epochs - epoch - 1)),
                      last=heads, best={"val_unseen_auc": best_auc, "epoch": max(
                          (h["epoch"] for h in history
                           if (h.get("val_unseen") or {}).get("attr_auc_mean") == best_auc), default=None)})

        def fmt(v):
            return "n/a" if v is None else f"{v:.3f}"
        summary = " ".join(f"{s}: auc={fmt(h.get('auc'))} top1={fmt(h.get('top1_all'))}"
                           for s, h in heads.items() if h)
        print(f"epoch {epoch + 1}/{epochs} ({epoch_times[-1]:.0f}s): loss={metrics['train_loss']:.4f} "
              f"{summary}", flush=True)

    torch.save({"model": model.state_dict(), "attributes": table.attributes, "config": cfg,
                "epoch": epochs}, run_dir / "model.pt")
    status.update(state="finished", eta_s=0, elapsed_s=time.time() - t_start)
    print(f"saved to {run_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="max images per split (smoke tests)")
    ap.add_argument("--final", action="store_true", help="also evaluate test_unseen")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, help="overrides `seed` in the config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set train.lr_head=3e-3 (repeatable)")
    ap.add_argument("--name", help="exact run directory name (default: <run_name>_<timestamp>)")
    args = ap.parse_args()

    cfg = load_config(args.config, ROOT)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    for item in args.set:
        key, _, value = item.partition("=")
        node, *path = key.split(".")
        target = cfg
        for k in [node, *path][:-1]:
            target = target.setdefault(k, {})
        target[key.split(".")[-1]] = yaml.safe_load(value)
    name = args.name or f"{cfg['run_name']}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = ROOT / args.out / name
    run_dir.mkdir(parents=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"))
    status = Status(run_dir / "status.json", run=run_dir.name, config=args.config)
    try:
        train(args, cfg, run_dir, status)
    except BaseException as e:
        status.update(state="failed", error=f"{type(e).__name__}: {e}",
                      traceback=traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    main()
