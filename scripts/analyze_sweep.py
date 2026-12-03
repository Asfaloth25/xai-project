"""Analyse saved predictions (preds_last_*.npz from export_preds.py), CPU only.

For each group of runs (runs named <group>_s<seed> are pooled over seeds):

1. Bootstrap CI over animals. With 15 val_unseen animals, which animals happen
   to be in the split matters far more than the seed. Per-animal top-1 (ranking
   among the 15) is averaged over seeds, then the 15 animals are resampled with
   replacement (photo-weighted accuracy, as in the sweep summary).

2. Generalized zero-shot (GZSL) with calibrated stacking (Chao et al., 2016).
   Candidates are all 99 animals. A constant gamma is subtracted from the scores
   of the 68 training ("seen") animals; acc_seen is measured on val_seen photos
   and acc_unseen on val_unseen photos. Reported: gamma = 0, the gamma that
   maximises the harmonic mean H, and AUSUC (area under the seen-unseen curve,
   which does not depend on choosing gamma). gamma* is chosen on validation and
   has to be fixed before any test_unseen evaluation.

3. Why animals fail. For each val_unseen animal: its accuracy, the animal it is
   most often confused with, and how many attributes separate their table rows.
   Spearman correlation between accuracy and the distance to the nearest other
   candidate row tells whether the table itself limits accuracy.

Usage: uv run python scripts/analyze_sweep.py runs/sweep1/*/
Writes analysis.txt and per_animal.csv next to the runs (in their parent dir).
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import load_table  # noqa: E402
from xai.matching import score_animals  # noqa: E402

N_BOOT = 5000
RNG = np.random.default_rng(0)


def load_run(run_dir):
    cfg = yaml.safe_load(open(run_dir / "config.yaml"))
    table = load_table(ROOT, cfg)
    z = {s: np.load(run_dir / f"preds_last_{s}.npz") for s in ("val_seen", "val_unseen")}
    return table, z


def row_distance(table, a, b):
    """Attributes (+ legs) that differ between two animals' closest table rows."""
    best = 10**9
    for va, la in table.rows[a]:
        for vb, lb in table.rows[b]:
            best = min(best, int((va != vb).sum()) + int(la != lb))
    return best


def per_animal(table, zu):
    """Top-1 among the animals present in zu (e.g. the 15 val_unseen), per animal, plus confusions."""
    true = [table.animals[i] for i in zu["a"]]
    cands = sorted(set(true))
    s = score_animals(zu["p"], zu["l"], table, cands)
    pred = [cands[i] for i in s.argmax(1)]
    out = {}
    for a in cands:
        idx = [i for i, t in enumerate(true) if t == a]
        preds = [pred[i] for i in idx]
        wrong = [p for p in preds if p != a]
        top_conf = max(set(wrong), key=wrong.count) if wrong else ""
        out[a] = dict(n=len(idx), correct=sum(p == a for p in preds),
                      confused_with=top_conf, conf_rate=wrong.count(top_conf) / len(idx) if wrong else 0.0)
    return out


def gzsl_curve(table, d_seen, d_unseen, n_grid=600):
    """Seen/unseen top-1 over all 99 animals for a grid of gammas (calibrated stacking).
    d_seen: predictions on photos of training animals; d_unseen: photos of held-out
    animals. gamma is subtracted from the scores of the training animals."""
    seen = np.array([table.animal_split[a] == "train" for a in table.animals])
    parts = []
    for d in (d_seen, d_unseen):
        s = score_animals(d["p"], d["l"], table, table.animals)
        s_seen, s_un = np.where(seen, s, -np.inf), np.where(~seen, s, -np.inf)
        parts.append((s_seen.max(1), s_seen.argmax(1), s_un.max(1), s_un.argmax(1), d["a"]))
    gaps = np.concatenate([bs - bu for bs, _, bu, _, _ in parts])
    grid = np.sort(np.concatenate([[-np.inf, 0.0, np.inf], np.quantile(gaps, np.linspace(0, 1, n_grid))]))

    def accs(g):
        bs, as_, bu, _, t = parts[0]
        acc_s = np.mean((as_ == t) & (bs - g > bu))
        bs, _, bu, au, t = parts[1]
        acc_u = np.mean((au == t) & (bu >= bs - g))
        return acc_s, acc_u

    return grid, accs


def h_mean(s, u):
    return 2 * s * u / (s + u) if s + u > 0 else 0.0


def gzsl(table, d_seen, d_unseen, gamma=None):
    """gamma=None: choose the gamma that maximises H (validation). Else use it as given."""
    grid, accs = gzsl_curve(table, d_seen, d_unseen)
    curve = np.array([accs(g) for g in grid])
    h = np.array([h_mean(s, u) for s, u in curve])
    order = np.argsort(curve[:, 1])
    ausuc = float(np.trapezoid(curve[order, 0], curve[order, 1]))
    s0, u0 = accs(0.0)
    g = float(grid[int(h.argmax())]) if gamma is None else gamma
    s, u = accs(g)
    return dict(s0=s0, u0=u0, h0=h_mean(s0, u0), gamma=g, s=s, u=u, h=h_mean(s, u), ausuc=ausuc)


def bootstrap(acc_by_animal, n_by_animal):
    animals = sorted(acc_by_animal)
    acc = np.array([acc_by_animal[a] for a in animals])
    n = np.array([n_by_animal[a] for a in animals], dtype=float)
    point = float((acc * n).sum() / n.sum())
    idx = RNG.integers(0, len(animals), size=(N_BOOT, len(animals)))
    boots = (acc[idx] * n[idx]).sum(1) / n[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def main():
    runs = [Path(r) for r in sys.argv[1:] if list(Path(r).glob("preds_last_val_unseen.npz"))]
    if not runs:
        sys.exit("no run with preds_last_val_unseen.npz (run scripts/export_preds.py first)")
    groups = defaultdict(list)
    for r in runs:
        name = r.name
        groups[name.rsplit("_s", 1)[0] if name.rsplit("_s", 1)[-1].isdigit() else name].append(r)
    out_dir = runs[0].parent

    lines, csv_rows = [], []
    lines.append("1) val_unseen top-1 among 15 animals: point estimate and 95% bootstrap CI over animals")
    lines.append(f"   {'group':18s} {'runs':>4s} {'top-1':>6s}   95% CI")
    gz_lines = ["", "2) GZSL over all 99 animals (acc on val_seen / val_unseen photos, H = harmonic mean)",
                f"   {'group':18s} {'seen':>5s} {'unseen':>6s} {'H':>5s} | {'gamma*':>6s} {'seen':>5s} "
                f"{'unseen':>6s} {'H':>5s} | {'AUSUC':>5s}"]
    fail_lines = ["", "3) Per-animal accuracy and confusions (pooled over seeds)"]

    for group, rdirs in groups.items():
        per_seed, gz = [], []
        for r in rdirs:
            table, z = load_run(r)
            per_seed.append(per_animal(table, z["val_unseen"]))
            gz.append(gzsl(table, z["val_seen"], z["val_unseen"]))
        animals = sorted(per_seed[0])
        n = {a: per_seed[0][a]["n"] for a in animals}
        acc = {a: np.mean([ps[a]["correct"] / ps[a]["n"] for ps in per_seed]) for a in animals}
        point, lo, hi = bootstrap(acc, n)
        lines.append(f"   {group:18s} {len(rdirs):4d} {100 * point:6.1f}   [{100 * lo:.1f}, {100 * hi:.1f}]")

        m = {k: np.mean([g[k] for g in gz]) for k in gz[0]}
        gz_lines.append(f"   {group:18s} {100 * m['s0']:5.1f} {100 * m['u0']:6.1f} {100 * m['h0']:5.1f} | "
                        f"{m['gamma']:6.1f} {100 * m['s']:5.1f} {100 * m['u']:6.1f} {100 * m['h']:5.1f} | "
                        f"{100 * m['ausuc']:5.1f}")

        cands = animals
        nearest = {a: min((row_distance(table, a, b), b) for b in cands if b != a) for a in cands}
        conf = {}
        for a in animals:
            c = [ps[a]["confused_with"] for ps in per_seed if ps[a]["confused_with"]]
            conf[a] = max(set(c), key=c.count) if c else ""
        rho, pval = spearmanr([acc[a] for a in animals], [nearest[a][0] for a in animals])
        fail_lines.append(f"   {group}: Spearman(acc, distance to nearest row) = {rho:.2f} (p = {pval:.3f})")
        for a in sorted(animals, key=lambda a: acc[a]):
            d_conf = row_distance(table, a, conf[a]) if conf[a] else None
            fail_lines.append(f"     {a:10s} acc {100 * acc[a]:5.1f}%  confused with {conf[a] or '-':10s}"
                              f" (rows differ in {d_conf if d_conf is not None else '-':>2} attrs)"
                              f"  nearest row: {nearest[a][1]} ({nearest[a][0]})")
            csv_rows.append([group, a, f"{acc[a]:.4f}", conf[a], d_conf if d_conf is not None else "",
                             nearest[a][1], nearest[a][0]])

    gz_lines.append("   gamma = 0 is the plain ranking; gamma* maximises H on validation (fix it before test).")
    text = "\n".join(lines + gz_lines + fail_lines)
    (out_dir / "analysis.txt").write_text(text + "\n")
    with open(out_dir / "per_animal.csv", "w") as f:
        f.write("group,animal,acc,confused_with,conf_row_distance,nearest_row,nearest_distance\n")
        for r in csv_rows:
            f.write(",".join(map(str, r)) + "\n")
    print(text)


if __name__ == "__main__":
    main()
