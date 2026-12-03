"""Save each run's val_seen / val_unseen predictions, for analysis without a GPU.

Uses model.pt (last epoch, the same model the sweep summary reports) and writes
runs/<run>/preds_last_<split>.npz with p (attribute probabilities), l (legs
probabilities), y (table targets) and a (animal index of each image).
test_unseen is never exported. Runs that already have the files are skipped.

Usage: uv run python scripts/export_preds.py runs/sweep1/*/
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xai.data import AnimalImages, build_transforms, index_images, load_table  # noqa: E402
from xai.model import AttributeNet  # noqa: E402
from xai.train import predict  # noqa: E402

SPLITS = ["val_seen", "val_unseen"]


def export(run_dir, device, splits=SPLITS):
    outs = {s: run_dir / f"preds_last_{s}.npz" for s in splits}
    if all(o.exists() for o in outs.values()):
        return "skipped"
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    table = load_table(ROOT, cfg)
    index = index_images(ROOT, cfg, table, report=False)
    model = AttributeNet(cfg["model"]["backbone"], len(ck["attributes"]), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    d = model.backbone.pretrained_cfg
    tf = build_transforms(cfg["data"]["img_size"], d["mean"], d["std"], train=False)
    for split, out in outs.items():
        dl = DataLoader(AnimalImages(index[split], table, tf), batch_size=128,
                        num_workers=cfg["data"]["num_workers"], multiprocessing_context="fork")
        p, l, y, a = predict(model, dl, device, device.type == "cuda")
        np.savez_compressed(out, p=p, l=l, y=y, a=a)
    return "ok"


def main():
    runs = [Path(r) for r in sys.argv[1:] if (Path(r) / "model.pt").exists()]
    if not runs:
        sys.exit("usage: export_preds.py runs/sweep1/*/   (dirs with a model.pt)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for i, run in enumerate(runs, 1):
        print(f"[{i}/{len(runs)}] {run.name}: {export(run, device)}", flush=True)


if __name__ == "__main__":
    main()
