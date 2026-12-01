"""Unattended pipeline: wait for the image download to finish, detect animals in
the new photos, then train each config in order. Progress goes to
runs/pipeline_status.json (shown by `python -m xai.status`) and runs/pipeline.log.

Usage:
  uv run python scripts/run_pipeline.py configs/scratch_resnet18.yaml configs/base.yaml
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS = ROOT / "runs" / "pipeline_status.json"
PY = [sys.executable]


def set_stage(stage, **extra):
    STATUS.parent.mkdir(exist_ok=True)
    STATUS.write_text(json.dumps(dict(stage=stage, since=time.time(), pid=os.getpid(), **extra)))
    print(f"[{time.strftime('%H:%M:%S')}] {stage}", flush=True)


def download_running():
    out = subprocess.run(["pgrep", "-f", "scripts/download_images.py"], capture_output=True, text=True)
    return any(int(p) != os.getpid() for p in out.stdout.split())


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        set_stage("failed", command=" ".join(cmd), returncode=r.returncode)
        sys.exit(r.returncode)


def main():
    configs = sys.argv[1:] or ["configs/scratch_resnet18.yaml"]
    set_stage("waiting for download")
    while download_running():
        time.sleep(60)
    set_stage("detecting animals")
    run(PY + ["scripts/detect_animals.py"])
    for i, cfg in enumerate(configs, 1):
        set_stage(f"training {i}/{len(configs)}: {cfg}", queue=configs)
        run(PY + ["-m", "xai.train", "--config", cfg])
    set_stage("done", queue=configs)


if __name__ == "__main__":
    main()
