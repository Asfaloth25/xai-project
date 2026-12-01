"""Show how the pipeline and the latest (or a given) training run are going.

Usage:
  uv run python -m xai.status              # pipeline stage + latest run
  uv run python -m xai.status runs/<run>   # a specific run
  uv run python -m xai.status --all        # one line per run
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def hms(s):
    if s is None:
        return "?"
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def data_progress():
    images = ROOT / "data" / "images"
    metas = list(images.glob("*/meta.csv"))
    n_img = sum(max(sum(1 for _ in open(m)) - 1, 0) for m in metas)
    det = ROOT / "data" / "processed" / "detections.csv"
    n_det = len({(r["animal_name"], r["file"]) for r in csv.DictReader(open(det))}) if det.exists() else 0
    return len(metas), n_img, n_det


def pipeline():
    p = RUNS / "pipeline_status.json"
    if not p.exists():
        return
    s = json.loads(p.read_text())
    n_animals, n_img, n_det = data_progress()
    run = "" if alive(s.get("pid")) or s["stage"] in ("done", "failed") else "  (process not running!)"
    print(f"PIPELINE: {s['stage']}{run}  (since {time.strftime('%H:%M', time.localtime(s['since']))})")
    print(f"  download: {n_animals}/99 animals, {n_img} photos | detection: {n_det}/{n_img} photos")


def latest_run():
    # Smoke tests (runs/smoke/...) are not real runs: only shown when asked by path.
    runs = sorted((p for p in RUNS.glob("**/status.json") if "smoke" not in p.parts),
                  key=lambda p: p.stat().st_mtime)
    return runs[-1].parent if runs else None


def show(run_dir):
    s = json.loads((run_dir / "status.json").read_text())
    state = s["state"]
    if state in ("running", "starting") and not alive(s.get("pid")):
        state += " (process not running: crashed or killed?)"
    print(f"RUN: {s['run']}  [{state}]  config={s.get('config')}  device={s.get('device', '?')}")
    if "images" in s:
        print(f"  images: {s['images']}")
    if s.get("steps_total"):
        frac = s.get("step", 0) / s["steps_total"]
        bar = "#" * int(30 * frac) + "-" * (30 - int(30 * frac))
        print(f"  [{bar}] {frac:5.1%}  epoch {s.get('epoch', 0)}/{s['epochs']}  "
              f"elapsed {hms(s.get('elapsed_s'))}  remaining ~{hms(s.get('eta_s'))}  "
              f"(updated {hms(time.time() - s['updated'])} ago)")
    if s.get("error"):
        print(f"  ERROR: {s['error']}")
    mpath = run_dir / "metrics.json"
    if mpath.exists():
        hist = json.loads(mpath.read_text())
        print(f"  {'epoch':>5s} {'loss':>7s} | {'seen auc':>8s} {'seen top1':>9s} | "
              f"{'unseen auc':>10s} {'top1 all':>8s} {'top1 split':>10s} {'class':>6s}")
        show_rows = hist if len(hist) <= 8 else hist[:2] + hist[-6:]
        for i, h in enumerate(show_rows):
            if len(hist) > 8 and i == 2:
                print(f"  {'...':>5s}")
            vs, vu = h.get("val_seen") or {}, h.get("val_unseen") or {}

            def f(v):
                return f"{v:.3f}" if isinstance(v, float) else "  -  "
            print(f"  {h['epoch']:5d} {h['train_loss']:7.4f} | {f(vs.get('attr_auc_mean')):>8s} "
                  f"{f((vs.get('topk_all') or {}).get('1')):>9s} | {f(vu.get('attr_auc_mean')):>10s} "
                  f"{f((vu.get('topk_all') or {}).get('1')):>8s} {f((vu.get('topk_split') or {}).get('1')):>10s} "
                  f"{f(vu.get('class_acc_all')):>6s}")
    if s.get("best", {}).get("epoch"):
        print(f"  best val_unseen AUC {s['best']['val_unseen_auc']:.3f} at epoch {s['best']['epoch']} (best.pt)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        for p in sorted(RUNS.glob("**/status.json"), key=lambda p: p.stat().st_mtime):
            s = json.loads(p.read_text())
            print(f"{s['run']:45s} {s['state']:9s} epoch {s.get('epoch', 0)}/{s.get('epochs', '?')}")
        return
    if not args.run:
        pipeline()
    run_dir = Path(args.run) if args.run else latest_run()
    if run_dir is None:
        print("RUN: no training run started yet")
        return
    show(run_dir if run_dir.is_absolute() else ROOT / run_dir)


if __name__ == "__main__":
    main()
