"""Test-time intervention: can a person fix wrong predictions by correcting a few attributes?

Simulation on test_unseen (zero-shot ranking among the 16 test animals). For each
photo, a "user" examines k attributes, one at a time, and sets each one to its
true value (the true animal's table row, the best-matching row for the frog).
Examining an attribute that was already right changes little: it just becomes
certain. Then the animals are ranked again.

Which attribute the user looks at next:
  decision    the attribute that most separates the current top-1 and top-2
              animals (the difference of their log-likelihood terms), re-computed
              after every correction. Needs no knowledge of the true animal: it is
              what an interface would show first ("these attributes decided it").
  uncertainty the attribute whose probability is closest to 0.5 (fixed order).
  random      random order (mean over 5 orders).
`legs` is never corrected (it is a separate head).

The user is an oracle with the table's answers: an upper bound for a real person,
who may also disagree with the table.

Output: runs/intervention/results.txt, curves.csv
Usage:  uv run python scripts/intervention.py
"""
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import load_table  # noqa: E402
from xai.matching import EPS, candidate_matrix  # noqa: E402

OUT = ROOT / "runs" / "intervention"
K_MAX = 10
MODELS = {  # label -> run dir pattern
    "ResNet-50, tabla original": "sweep1/r50_crop_e15_s*",
    "ResNet-50, tabla 300": "sweep2/r50_ext300_e15_s*",
    "ResNet-18, tabla original": "sweep1/r18_scratch_e100_s*",
}
STRATEGIES = ["decision", "uncertainty", "random"]


class Photo:
    """Ranking of one photo among the candidate animals, with corrections applied."""

    def __init__(self, p, legs_p, V, Lg, owner):
        self.p = np.clip(p.astype(float), EPS, 1 - EPS)
        self.V, self.owner = V, owner
        self.legs_term = np.log(np.clip(legs_p, EPS, 1))[Lg]

    def terms(self):  # (R, A) log p(attribute = row value)
        return np.where(self.V == 1, np.log(self.p), np.log(1 - self.p))

    def ranking(self):
        row = self.terms().sum(1) + self.legs_term
        n = self.owner.max() + 1
        best = np.full(n, -np.inf)
        best_row = np.zeros(n, dtype=int)
        for r, i in enumerate(self.owner):
            if row[r] > best[i]:
                best[i], best_row[i] = row[r], r
        order = np.argsort(-best)
        return order, best_row


def simulate(photo, true_vec, true_animal, strategy, rng):
    hits = []
    checked = np.zeros(len(photo.p), dtype=bool)
    fixed_order = None
    if strategy == "uncertainty":
        fixed_order = list(np.argsort(np.abs(photo.p - 0.5)))
    elif strategy == "random":
        fixed_order = list(rng.permutation(len(photo.p)))
    for k in range(K_MAX + 1):
        order, best_row = photo.ranking()
        hits.append(order[0] == true_animal)
        if k == K_MAX:
            break
        if strategy == "decision":
            t = photo.terms()
            c = np.abs(t[best_row[order[0]]] - t[best_row[order[1]]])
            c[checked] = -1
            a = int(np.argmax(c)) if c.max() > 1e-9 else \
                int(np.argmin(np.where(checked, np.inf, np.abs(photo.p - 0.5))))
        else:
            a = next(x for x in fixed_order if not checked[x])
        checked[a] = True
        photo.p[a] = 1 - EPS if true_vec[a] == 1 else EPS
    return hits


def run_curves(run_dir, strategy, rng):
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    table = load_table(ROOT, cfg)
    z = np.load(run_dir / "preds_last_test_unseen.npz")
    true = [table.animals[i] for i in z["a"]]
    cands = sorted(set(true))
    V, Lg, owner = candidate_matrix(table, cands)
    curves, first_fix = [], []
    for i, name in enumerate(true):
        t = cands.index(name)
        # true row: for an animal with several rows, the one closest to the prediction
        rows = [r for r in range(len(owner)) if owner[r] == t]
        photo = Photo(z["p"][i], z["l"][i], V, Lg, owner)
        tr = photo.terms()
        true_vec = V[max(rows, key=lambda r: tr[r].sum())]
        reps = 5 if strategy == "random" else 1
        h = np.mean([simulate(Photo(z["p"][i], z["l"][i], V, Lg, owner), true_vec, t, strategy, rng)
                     for _ in range(reps)], axis=0)
        curves.append(h)
        first_fix.append(name)
    return np.array(curves), first_fix


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = ["Test-time intervention on test_unseen (top-1 among the 16 test animals, mean over 3 seeds)",
             "k = attributes examined and set to the table value (oracle user)", ""]
    csv_rows = ["model,strategy,k,top1"]
    per_animal = {}
    for label, pattern in MODELS.items():
        runs = sorted(r for r in (ROOT / "runs").glob(pattern) if ".old_" not in r.name)
        lines.append(f"== {label} ({len(runs)} seeds)")
        lines.append("   strategy     " + " ".join(f"k={k:<3d}" for k in range(K_MAX + 1)))
        for strategy in STRATEGIES:
            seed_curves = []
            for r in runs:
                c, names = run_curves(r, strategy, rng)
                seed_curves.append(c.mean(0))
                if strategy == "decision":
                    for n, row in zip(names, c):
                        per_animal.setdefault(label, {}).setdefault(n, []).append(row)
            mean = np.mean(seed_curves, 0)
            lines.append(f"   {strategy:12s} " + " ".join(f"{100 * v:5.1f}" for v in mean))
            csv_rows += [f'"{label}",{strategy},{k},{v:.4f}' for k, v in enumerate(mean)]
        pa = per_animal[label]
        lines.append("   per animal, decision strategy: top-1 with k = 0 -> 1 -> 3 -> 5")
        for n in sorted(pa, key=lambda n: np.mean(pa[n], 0)[0]):
            m = np.mean(pa[n], 0)
            lines.append(f"     {n:10s} {100 * m[0]:5.1f} -> {100 * m[1]:5.1f} -> {100 * m[3]:5.1f} -> {100 * m[5]:5.1f}")
        lines.append("")
    text = "\n".join(lines)
    (OUT / "results.txt").write_text(text + "\n")
    (OUT / "curves.csv").write_text("\n".join(csv_rows) + "\n")
    print(text)


if __name__ == "__main__":
    main()
