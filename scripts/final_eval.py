"""Final, one-time evaluation on test_unseen (the 16 animals kept "in the pocket").

The protocol is fixed in this file before looking at any test result:
  - models: the sweep runs of FINAL_GROUPS (3 seeds each), already trained on the
    68 training animals only; nothing is retrained or tuned here;
  - zero-shot: top-1 / top-5 ranking among the 16 test animals (chance 6.25%),
    mean +- std over seeds and a 95% bootstrap CI over animals;
  - generalized zero-shot over all 99 animals: seen accuracy on val_seen photos,
    unseen accuracy on test_unseen photos, with gamma = 0 and with the gamma*
    chosen on validation for that same run (never on test);
  - per-animal accuracy and confusions; ImageNet-1k classes (cavy, lynx, penguin)
    reported apart, since the pretrained ResNet-50 has seen them.

Second evaluation (`--eval final2`, runs/final2/), decided after sweep2 on
validation and written here before looking at the test set: the ResNet-50 trained
with more animals (tables 150 and 300) and the annotator control (68llm).
Primary hypothesis: the 300-animal model beats the original-table model
(sweep1/r50_crop_e15, whose test predictions come from the first evaluation) on
the 16 test animals; reported as the paired difference per animal, with a 95%
paired bootstrap CI and a Wilcoxon test. 150 and 68llm are secondary. Note for
the report: this is the second look at test_unseen.

Each evaluation refuses to run if its results.txt exists: the test set is
evaluated once per protocol. `--dry-run` executes the whole code path using
val_unseen in place of test_unseen (writes to runs/smoke/<eval>_dry/).

Usage:
  uv run python scripts/final_eval.py --dry-run                 # safe check, no test data
  uv run python scripts/final_eval.py                           # first evaluation (done)
  uv run python scripts/final_eval.py --eval final2 --dry-run
  uv run python scripts/final_eval.py --eval final2             # second evaluation
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_sweep import bootstrap, gzsl, per_animal  # noqa: E402
from export_preds import export  # noqa: E402
from xai.data import load_table  # noqa: E402
from xai.matching import score_animals, topk_accuracy  # noqa: E402

EVALS = {
    "final": dict(sweep="sweep1", groups=["r50_crop_e15", "r18_scratch_e100"], baseline=None),
    "final2": dict(sweep="sweep2", groups=["r50_ext300_e15", "r50_ext150_e15", "r50_ext68llm_e15"],
                   baseline=("sweep1", "r50_crop_e15")),  # primary: r50_ext300_e15 vs baseline
}
SEEDS = [0, 1, 2]
N_BOOT = 10000
IMAGENET_1K = {"cavy", "lynx", "penguin"}  # test animals that are ImageNet-1k classes


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        return "unknown"


def topk_split(table, d):
    true = [table.animals[i] for i in d["a"]]
    cands = sorted(set(true))
    pos = {a: i for i, a in enumerate(cands)}
    s = score_animals(d["p"], d["l"], table, cands)
    return topk_accuracy(s, [pos[t] for t in true], [1, 5]), len(cands)


def paired(group_acc, base, groups):
    """Paired per-animal comparison of each group against the baseline (same test animals)."""
    from scipy.stats import wilcoxon
    b_acc, n_by = group_acc[base]
    animals = sorted(b_acc)
    b = np.array([b_acc[a] for a in animals])
    n = np.array([n_by[a] for a in animals], dtype=float)
    idx = np.random.default_rng(0).integers(0, len(animals), size=(N_BOOT, len(animals)))
    w = lambda x, i: (x[i] * n[i]).sum(-1) / n[i].sum(-1)  # noqa: E731
    full = np.arange(len(animals))
    out = [f"== Paired comparison against {base} (diff = group - baseline, per animal, photo-weighted)"]
    for i, g in enumerate(groups):
        v_acc, v_n = group_acc[g]
        assert sorted(v_acc) == animals and all(v_n[a] == n_by[a] for a in animals), "different eval set"
        v = np.array([v_acc[a] for a in animals])
        lo, hi = np.percentile(w(v, idx) - w(b, idx), [2.5, 97.5])
        d = v - b
        out.append(f"  {'PRIMARY ' if i == 0 else 'secondary'} {g:18s} diff {100 * (w(v, full) - w(b, full)):+5.1f} "
                   f"[{100 * lo:+.1f}, {100 * hi:+.1f}]  up {int((d > 0.01).sum())} / down {int((d < -0.01).sum())}"
                   f"  Wilcoxon p = {wilcoxon(v, b).pvalue:.3f}")
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="final", choices=list(EVALS))
    ap.add_argument("--dry-run", action="store_true", help="use val_unseen instead of test_unseen")
    ap.add_argument("--sweep", help="(dry run only) another sweep directory, for testing")
    args = ap.parse_args()
    if args.sweep and not args.dry_run:
        sys.exit("--sweep is only for --dry-run")
    ev = EVALS[args.eval]
    FINAL_GROUPS = ev["groups"]
    sweep = ROOT / args.sweep if args.sweep else ROOT / "runs" / ev["sweep"]

    test_split = "val_unseen" if args.dry_run else "test_unseen"
    out_dir = ROOT / "runs" / (f"smoke/{args.eval}_dry" if args.dry_run else args.eval)
    if (out_dir / "results.txt").exists() and not args.dry_run:
        sys.exit(f"{out_dir}/results.txt exists: test_unseen has already been evaluated. Stop here.")
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = {g: [sweep / f"{g}_s{s}" for s in SEEDS] for g in FINAL_GROUPS}
    base_runs = []
    if ev["baseline"]:
        base_runs = [ROOT / "runs" / ev["baseline"][0] / f"{ev['baseline'][1]}_s{s}" for s in SEEDS]
    missing = [str(r) for rs in runs.values() for r in rs
               if not (args.dry_run or (r / "model.pt").exists()) or not (r / "preds_last_val_seen.npz").exists()]
    missing += [str(r) for r in base_runs if not (r / f"preds_last_{test_split}.npz").exists()]
    if missing:
        sys.exit("missing model.pt or validation predictions (run export_preds.py first):\n  "
                 + "\n  ".join(missing))

    # 1. Fix gamma* on validation and record the protocol BEFORE any test prediction.
    protocol = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), git_commit=git_commit(),
                    test_split=test_split, groups=FINAL_GROUPS, seeds=SEEDS, runs={},
                    baseline=ev["baseline"],
                    primary=(f"{FINAL_GROUPS[0]} vs {ev['baseline'][1]}: paired per-animal top-1 difference"
                             if ev["baseline"] else None))
    for g, rdirs in [*runs.items(), ("baseline", base_runs)]:
        for r in rdirs:
            cfg = yaml.safe_load(open(r / "config.yaml"))
            table = load_table(ROOT, cfg)
            zs = np.load(r / "preds_last_val_seen.npz")
            zu = np.load(r / "preds_last_val_unseen.npz")
            protocol["runs"][r.name] = dict(gamma_val=gzsl(table, zs, zu)["gamma"])
    json.dump(protocol, open(out_dir / "protocol.json", "w"), indent=1)
    print("protocol fixed:", json.dumps(protocol["runs"]), flush=True)

    # 2. Predict the test split with each model (once).
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for g, rdirs in runs.items():
        for r in rdirs:
            if args.dry_run and (r / f"preds_last_{test_split}.npz").exists():
                continue  # val_unseen predictions already exported by the sweep
            print(f"predicting {test_split}: {r.name} -> {export(r, device, [test_split])}", flush=True)

    # 3. Metrics.
    lines = [f"Final evaluation on {test_split} ({'DRY RUN, not the test set' if args.dry_run else 'test set'})",
             f"git {protocol['git_commit'][:10]}, {protocol['created']}", ""]
    per_animal_rows = []
    group_acc = {}
    if base_runs:
        runs = {f"baseline {ev['baseline'][1]}": base_runs, **runs}
    for g, rdirs in runs.items():
        top1, top5, gz, ps = [], [], [], []
        for r in rdirs:
            cfg = yaml.safe_load(open(r / "config.yaml"))
            table = load_table(ROOT, cfg)
            dt = np.load(r / f"preds_last_{test_split}.npz")
            zs = np.load(r / "preds_last_val_seen.npz")
            tk, n_cands = topk_split(table, dt)
            top1.append(tk[1])
            top5.append(tk[5])
            gz.append(gzsl(table, zs, dt, gamma=protocol["runs"][r.name]["gamma_val"]))
            ps.append(per_animal(table, dt))
        animals = sorted(ps[0])
        n = {a: ps[0][a]["n"] for a in animals}
        acc = {a: np.mean([p[a]["correct"] / p[a]["n"] for p in ps]) for a in animals}
        point, lo, hi = bootstrap(acc, n)
        group_acc[g] = (acc, n)
        m = {k: np.mean([x[k] for x in gz]) for k in gz[0]}
        in1k = [a for a in animals if a in IMAGENET_1K]
        rest = [a for a in animals if a not in IMAGENET_1K]
        sub = lambda grp: sum(acc[a] * n[a] for a in grp) / sum(n[a] for a in grp) if grp else float("nan")  # noqa: E731

        lines += [f"== {g} ({len(rdirs)} seeds, {n_cands} candidate animals, chance top-1 {100 / n_cands:.1f}%)",
                  f"  top-1 {100 * np.mean(top1):.1f} +- {100 * np.std(top1, ddof=1):.1f} (seeds)   "
                  f"95% CI over animals [{100 * lo:.1f}, {100 * hi:.1f}]",
                  f"  top-5 {100 * np.mean(top5):.1f} +- {100 * np.std(top5, ddof=1):.1f}",
                  f"  ImageNet-1k animals ({', '.join(in1k) or '-'}): {100 * sub(in1k):.1f}   others: {100 * sub(rest):.1f}",
                  f"  GZSL gamma=0:            seen {100 * m['s0']:.1f}  unseen {100 * m['u0']:.1f}  H {100 * m['h0']:.1f}",
                  f"  GZSL gamma*={m['gamma']:.1f} (val):    seen {100 * m['s']:.1f}  unseen {100 * m['u']:.1f}  H {100 * m['h']:.1f}",
                  f"  AUSUC {100 * m['ausuc']:.1f}",
                  "  per animal (mean over seeds):"]
        for a in sorted(animals, key=lambda a: -acc[a]):
            c = [p[a]["confused_with"] for p in ps if p[a]["confused_with"]]
            conf = max(set(c), key=c.count) if c else "-"
            lines.append(f"    {a:10s} {100 * acc[a]:5.1f}%  confused with {conf}")
            per_animal_rows.append(f"{g},{a},{acc[a]:.4f},{conf}")
        lines.append("")

    if base_runs:
        lines += paired(group_acc, f"baseline {ev['baseline'][1]}", FINAL_GROUPS)
    text = "\n".join(lines)
    (out_dir / "per_animal.csv").write_text("group,animal,acc,confused_with\n" + "\n".join(per_animal_rows) + "\n")
    (out_dir / "results.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
