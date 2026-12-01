"""Split animals (not images) into train / val_unseen / test_unseen.

- train:       animals whose images are used for training. Their images will
               later be split again (image level) into train/val.
- val_unseen:  animals never seen in training, used for model selection and
               for checking generalization during development.
- test_unseen: the "pocket" set. Never seen in training and never used for
               decisions; evaluate on it only at the very end.

Constraints (a seed is accepted only if all hold):
- Stratified by Zoo class; every class has >= 1 test_unseen animal.
- Animals with identical visual vectors (e.g. bass/chub) stay together, so a
  held-out animal never has an indistinguishable twin in train.
- Every binary visual attribute has >= MIN_POS positive train animals (or all
  of its positives, if it has fewer), and every `legs` value appears in train,
  so held-out animals only need concepts the model can learn.

Usage: python scripts/make_animal_splits.py [--seed N]
"""
import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "data" / "processed" / "zoo_visual.csv"
OUT = ROOT / "data" / "processed" / "animal_splits.csv"

VAL_FRAC = 0.15
TEST_FRAC = 0.15
MIN_POS = 2
ZOO_VISUAL = ["hair", "feathers", "fins", "legs", "tail"]


def load():
    rows = list(csv.DictReader(open(TABLE)))
    cols = list(rows[0].keys())
    visual = ZOO_VISUAL + cols[cols.index("catsize") + 1:cols.index("type")]
    by_name = defaultdict(list)  # 'frog' has two rows
    for r in rows:
        by_name[r["animal_name"]].append(r)
    return by_name, visual


def units_by_class(by_name, visual):
    """Group animals with identical visual vectors into indivisible units."""
    groups = defaultdict(list)
    for name, rs in by_name.items():
        key = tuple(tuple(r[c] for c in visual) for r in rs)
        groups[(rs[0]["type_name"], key)].append(name)
    per_class = defaultdict(list)
    for (cls, _), names in groups.items():
        per_class[cls].append(sorted(names))
    return per_class


def assign(per_class, rng):
    split = {}
    for cls in sorted(per_class):
        units = sorted(per_class[cls])
        rng.shuffle(units)
        n = sum(len(u) for u in units)
        n_test = max(1, round(TEST_FRAC * n))
        n_val = round(VAL_FRAC * n)
        counts = {"test_unseen": 0, "val_unseen": 0}
        for u in units:
            if counts["test_unseen"] + len(u) <= n_test:
                target = "test_unseen"
            elif counts["val_unseen"] + len(u) <= n_val:
                target = "val_unseen"
            else:
                target = "train"
            if target != "train":
                counts[target] += len(u)
            for name in u:
                split[name] = target
        if counts["test_unseen"] == 0:
            return None
    return split


def coverage_ok(split, by_name, visual):
    train = [r for n, rs in by_name.items() if split[n] == "train" for r in rs]
    for a in visual:
        if a == "legs":
            needed = {r["legs"] for rs in by_name.values() for r in rs}
            if needed - {r["legs"] for r in train}:
                return False
        else:
            total = len({n for n, rs in by_name.items() for r in rs if r[a] == "1"})
            in_train = len({r["animal_name"] for r in train if r[a] == "1"})
            # Rare attributes (fewer than MIN_POS animals) keep all positives in train.
            if in_train < min(MIN_POS, total):
                return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="first seed to try")
    args = ap.parse_args()
    by_name, visual = load()
    per_class = units_by_class(by_name, visual)
    for seed in range(args.seed, args.seed + 10000):
        split = assign(per_class, random.Random(seed))
        if split and coverage_ok(split, by_name, visual):
            break
    else:
        sys.exit("No seed satisfied the constraints")

    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["animal_name", "type_name", "split"])
        for name in sorted(by_name):
            w.writerow([name, by_name[name][0]["type_name"], split[name]])

    print(f"seed={seed} -> {OUT}")
    for s in ["train", "val_unseen", "test_unseen"]:
        names = sorted(n for n in split if split[n] == s)
        print(f"{s:12s} {len(names):3d}")
    for cls in sorted(per_class):
        c = {s: sum(1 for n in split if split[n] == s and by_name[n][0]["type_name"] == cls)
             for s in ["train", "val_unseen", "test_unseen"]}
        print(f"  {cls:13s} " + "  ".join(f"{s}={v}" for s, v in c.items()))


if __name__ == "__main__":
    main()
