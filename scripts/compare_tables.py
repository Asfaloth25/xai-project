"""Paired comparison of the extended tables (sweep2) against the original table (sweep1).

The 15 val_unseen animals and their table rows are identical in every table, so
the comparison is paired by animal: for each animal, the top-1 accuracy (mean
over seeds) with the extended table minus the accuracy with the original one.
Reports the mean difference with a paired bootstrap CI over animals (the same
resampled animals for both models), how many animals improve / get worse, and a
Wilcoxon signed-rank test on the per-animal differences.

Output: runs/sweep2/compare_tables.txt
Usage:  uv run python scripts/compare_tables.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_sweep import load_run, per_animal  # noqa: E402

N_BOOT = 10000
# (label, baseline group dir pattern, [(label, variant pattern), ...])
COMPARISONS = [
    ("ResNet-50", "sweep1/r50_crop_e15_s*", [
        ("68llm (Claude labels)", "sweep2/r50_ext68llm_e15_s*"),
        ("150 animals", "sweep2/r50_ext150_e15_s*"),
        ("300 animals", "sweep2/r50_ext300_e15_s*"),
    ]),
    ("ResNet-18", "sweep1/r18_scratch_e100_s*", [
        ("68llm (Claude labels)", "sweep2/r18_ext68llm_e100_s*"),
        ("150 animals", "sweep2/r18_ext150_e100_s*"),
        ("300 animals", "sweep2/r18_ext300_e100_s*"),
    ]),
]


def group_acc(pattern):
    """Per-animal val_unseen top-1 (mean over seeds) and photos per animal, or None."""
    runs = [r for r in sorted((ROOT / "runs").glob(pattern))
            if ".old_" not in r.name and (r / "preds_last_val_unseen.npz").exists()]
    if not runs:
        return None
    per_seed = []
    for r in runs:
        table, z = load_run(r)
        per_seed.append(per_animal(table, z["val_unseen"]))
    animals = sorted(per_seed[0])
    acc = {a: np.mean([ps[a]["correct"] / ps[a]["n"] for ps in per_seed]) for a in animals}
    n = {a: per_seed[0][a]["n"] for a in animals}
    return acc, n, len(runs)


def weighted(acc, n, idx):
    return (acc[idx] * n[idx]).sum(-1) / n[idx].sum(-1)


def main():
    rng = np.random.default_rng(0)
    lines = ["val_unseen top-1 among the 15 animals, paired by animal against the original table",
             "(diff = variant - original, photo-weighted like analyze_sweep; 95% paired bootstrap CI",
             " over animals; up/down = animals that improve / get worse; Wilcoxon on per-animal diffs)", ""]
    for model, base_pat, variants in COMPARISONS:
        base = group_acc(base_pat)
        if base is None:
            continue
        b_acc, n_by, b_runs = base
        animals = sorted(b_acc)
        b = np.array([b_acc[a] for a in animals])
        n = np.array([n_by[a] for a in animals], dtype=float)
        idx = rng.integers(0, len(animals), size=(N_BOOT, len(animals)))
        lines.append(f"{model}: original table ({b_runs} seeds) {100 * weighted(b, n, np.arange(len(b))):.1f}")
        for label, pat in variants:
            var = group_acc(pat)
            if var is None:
                lines.append(f"  {label:22s} (no runs yet)")
                continue
            v_acc, v_n, v_runs = var
            assert sorted(v_acc) == animals and all(v_n[a] == n_by[a] for a in animals), "different eval set"
            v = np.array([v_acc[a] for a in animals])
            full = np.arange(len(animals))
            diff = weighted(v, n, full) - weighted(b, n, full)
            boots = weighted(v, n, idx) - weighted(b, n, idx)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            d = v - b
            up, down = int((d > 0.01).sum()), int((d < -0.01).sum())
            p = wilcoxon(v, b).pvalue
            lines.append(f"  {label:22s} {100 * weighted(v, n, full):5.1f}  diff {100 * diff:+5.1f} "
                         f"[{100 * lo:+.1f}, {100 * hi:+.1f}]  up {up:2d} / down {down:2d}  "
                         f"Wilcoxon p = {p:.3f}  ({v_runs} seeds)")
            moves = sorted(zip(d, animals))
            lines.append("    biggest changes: " + ", ".join(f"{a} {100 * x:+.0f}" for x, a in moves[:3])
                         + " | " + ", ".join(f"{a} {100 * x:+.0f}" for x, a in moves[-3:][::-1]))
        lines.append("")
    text = "\n".join(lines)
    (ROOT / "runs" / "sweep2" / "compare_tables.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
