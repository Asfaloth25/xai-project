"""Train a grid of configurations x seeds one after another, then summarise them.

With only 15 val_unseen animals, a single run's top-1 moves by several points
from the seed alone, so every configuration is trained with several seeds and
reported as mean +- std. Model selection uses val_unseen only; test_unseen is
never touched here (that is `xai.train --final`, once, at the end).

Runs go to runs/<sweep>/<group>_s<seed>/. Re-running the same command resumes:
finished runs are skipped, unfinished ones are moved aside and trained again.

Usage:
  uv run python scripts/sweep.py                       # full grid, 3 seeds
  uv run python scripts/sweep.py --groups r50_crop_e15 --seeds 0
  uv run python scripts/sweep.py --summary-only        # just rebuild the table
"""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# group -> (config, extra args for xai.train)
GRID = {
    "r50_crop_e15": ("configs/base.yaml", ["--epochs", "15"]),
    "r50_crop_e30": ("configs/base.yaml", ["--epochs", "30"]),
    "r50_full_e15": ("configs/resnet50_fullphoto.yaml", ["--epochs", "15"]),
    "r50_full_e30": ("configs/resnet50_fullphoto.yaml", ["--epochs", "30"]),
    "r18_scratch_e100": ("configs/scratch_resnet18.yaml", ["--epochs", "100"]),
    "r18_scratch_e300": ("configs/scratch_resnet18.yaml", ["--epochs", "300"]),
    # "More training animals" (runs/sweep2); the 68-animal baselines are r50_crop_e15 / r18_scratch_e100.
    "r50_ext68llm_e15": ("configs/ext68llm_resnet50.yaml", ["--epochs", "15"]),
    "r50_ext150_e15": ("configs/ext150_resnet50.yaml", ["--epochs", "15"]),
    "r50_ext300_e15": ("configs/ext300_resnet50.yaml", ["--epochs", "15"]),
    "r18_ext68llm_e100": ("configs/ext68llm_resnet18.yaml", ["--epochs", "100"]),
    "r18_ext150_e100": ("configs/ext150_resnet18.yaml", ["--epochs", "100"]),
    "r18_ext300_e100": ("configs/ext300_resnet18.yaml", ["--epochs", "100"]),
}
EXT_GROUPS = [g for g in GRID if "_ext" in g]

METRICS = [  # (column, split, getter)
    ("unseen_top1", "val_unseen", lambda m: m["topk_split"]["1"]),
    ("unseen_top5", "val_unseen", lambda m: m["topk_split"]["5"]),
    ("unseen_auc", "val_unseen", lambda m: m["attr_auc_mean"]),
    ("unseen_top1_gzsl", "val_unseen", lambda m: m["topk_all"]["1"]),
    ("seen_top1", "val_seen", lambda m: m["topk_all"]["1"]),
    ("seen_auc", "val_seen", lambda m: m["attr_auc_mean"]),
]


def state(run_dir):
    try:
        return json.load(open(run_dir / "status.json")).get("state")
    except (OSError, ValueError):
        return None


def run_group(sweep_dir, group, seed, extra):
    config, args = GRID[group]
    name = f"{group}_s{seed}"
    run_dir = sweep_dir / name
    if state(run_dir) == "finished":
        return "skipped"
    if run_dir.exists():  # interrupted or failed: keep it for inspection, start over
        shutil.move(run_dir, sweep_dir / f"{name}.old_{time.strftime('%H%M%S')}")
    cmd = [sys.executable, "-u", "-m", "xai.train", "--config", config, *args,
           "--seed", str(seed), "--out", str(sweep_dir.relative_to(ROOT)), "--name", name, *extra]
    print("$", " ".join(cmd), flush=True)
    return "ok" if subprocess.run(cmd, cwd=ROOT).returncode == 0 else "failed"


def family(group):
    return group.rsplit("_e", 1)[0]  # r50_crop / r50_full / r18_scratch


def eta(sweep_dir, groups, seeds):
    """Remaining time, from the seconds per epoch measured on finished runs."""
    per_epoch, remaining, unknown = {}, 0.0, []
    for st in sweep_dir.glob("*_s*/status.json"):
        s = json.load(open(st))
        if s.get("state") == "finished" and ".old_" not in st.parent.name:
            g = st.parent.name.rsplit("_s", 1)[0]
            per_epoch.setdefault(family(g), []).append(s["elapsed_s"] / s["epochs"])
    rate = {f: statistics.mean(v) for f, v in per_epoch.items()}
    done = 0
    for g in groups:
        epochs = int(GRID[g][1][GRID[g][1].index("--epochs") + 1])
        for seed in seeds:
            run_dir = sweep_dir / f"{g}_s{seed}"
            st = state(run_dir)
            if st == "finished":
                done += 1
            elif st == "running":
                remaining += json.load(open(run_dir / "status.json")).get("eta_s") or 0
            elif family(g) in rate:
                remaining += rate[family(g)] * epochs
            else:
                unknown.append(f"{g}_s{seed}")
    total = len(groups) * len(seeds)
    print(f"progress: {done}/{total} runs finished")
    print("seconds per epoch: " + ", ".join(f"{f}={r:.0f}s" for f, r in rate.items()))
    msg = f"remaining: ~{remaining / 3600:.1f} h"
    if unknown:
        msg += f" + {len(unknown)} runs with no timing yet ({', '.join(sorted({family(u.rsplit('_s', 1)[0]) for u in unknown}))})"
    print(msg + "\n")


def summarise(sweep_dir):
    rows = []
    for run_dir in sorted(sweep_dir.glob("*_s*")):
        if ".old_" in run_dir.name or state(run_dir) != "finished":
            continue
        last = json.load(open(run_dir / "metrics.json"))[-1]  # last epoch, no peeking
        group, seed = run_dir.name.rsplit("_s", 1)
        row = {"group": group, "seed": int(seed)}
        for col, split, get in METRICS:
            row[col] = get(last[split])
        rows.append(row)
    if not rows:
        print("no finished runs yet")
        return
    cols = [c for c, _, _ in METRICS]
    with open(sweep_dir / "runs.csv", "w") as f:
        f.write(",".join(["group", "seed", *cols]) + "\n")
        for r in rows:
            f.write(",".join([r["group"], str(r["seed"])] + [f"{r[c]:.4f}" for c in cols]) + "\n")

    lines = [f"{'group':18s} {'n':>2s} " + " ".join(f"{c:>17s}" for c in cols)]
    for group in [g for g in GRID if any(r["group"] == g for r in rows)]:
        rs = [r for r in rows if r["group"] == group]
        cells = []
        for c in cols:
            vals = [100 * r[c] for r in rs]
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            cells.append(f"{statistics.mean(vals):9.1f} +- {sd:4.1f}")
        lines.append(f"{group:18s} {len(rs):2d} " + " ".join(f"{c:>17s}" for c in cells))
    lines += ["", "mean +- std over seeds, last epoch, in %. unseen_top1/top5: ranking among the",
              "15 val_unseen animals; unseen_top1_gzsl: among all 99 (generalized zero-shot)."]
    text = "\n".join(lines)
    (sweep_dir / "summary.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="sweep1", help="directory under runs/")
    ap.add_argument("--groups", nargs="*", choices=list(GRID),
                    help="default: the original 6 groups for sweep1, the ext groups for any other sweep")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("extra", nargs=argparse.REMAINDER,
                    help="after `--`: extra args for every xai.train call (e.g. -- --limit 64)")
    args = ap.parse_args()
    extra = [a for a in args.extra if a != "--"]
    if not args.groups:
        args.groups = [g for g in GRID if g not in EXT_GROUPS] if args.sweep == "sweep1" else EXT_GROUPS

    sweep_dir = ROOT / "runs" / args.sweep
    sweep_dir.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        jobs = [(g, s) for g in args.groups for s in args.seeds]
        t0, results = time.time(), []
        for i, (group, seed) in enumerate(jobs, 1):
            print(f"\n=== [{i}/{len(jobs)}] {group} seed {seed}  "
                  f"(elapsed {(time.time() - t0) / 60:.0f} min) ===", flush=True)
            results.append((group, seed, run_group(sweep_dir, group, seed, extra)))
        failed = [f"{g}_s{s}" for g, s, r in results if r == "failed"]
        print(f"\nsweep done in {(time.time() - t0) / 60:.0f} min"
              + (f"; FAILED: {', '.join(failed)}" if failed else ""))
    else:
        eta(sweep_dir, args.groups, args.seeds)
    summarise(sweep_dir)


if __name__ == "__main__":
    main()
