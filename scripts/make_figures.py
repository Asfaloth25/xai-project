"""Figures for the report -> report/figures/.

  results_ci.png      top-1 on unseen animals with 95% bootstrap CIs (validation sweep + final test)
  gzsl.png            seen vs unseen accuracy as gamma varies (calibrated stacking)
  per_animal_test.png per-animal top-1 on the 16 test animals, both final models
  faithfulness.png    deletion / insertion curves (copied from scripts/deletion_test.py)
  saliency_layers.png same photo, Grad-CAM at layer4 vs layer3
  audit_rise.png      two audit RISE sheets (pony horns, sea snake stripes)

Needs runs/sweep1 (with preds_last_*.npz), runs/final and the earlier saliency runs.
Usage: uv run python scripts/make_figures.py
"""
import csv
import re
import shutil
import sys
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_sweep import gzsl_curve  # noqa: E402
from xai.data import load_table  # noqa: E402

OUT = ROOT / "report" / "figures"
SWEEP = ROOT / "runs" / "sweep1"
FINAL = ROOT / "runs" / "final"

# Reference palette (dataviz skill), light mode: categorical slots 1 and 2.
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"r50": BLUE, "r18": ORANGE}
MODEL_LABEL = {"r50": "ResNet-50 preentrenada", "r18": "ResNet-18 desde cero"}
GROUP_LABEL = {
    "r50_crop_e15": "recorte, 15 ép.", "r50_crop_e30": "recorte, 30 ép.",
    "r50_full_e15": "foto entera, 15 ép.", "r50_full_e30": "foto entera, 30 ép.",
    "r18_scratch_e100": "100 ép.", "r18_scratch_e300": "300 ép.",
}
SEEDS = [0, 1, 2]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def family(group):
    return group.split("_")[0]


# ---------------------------------------------------------------- 1. results with CIs
def parse_val_ci():
    rows = {}
    for line in (SWEEP / "analysis.txt").read_text().splitlines():
        m = re.match(r"\s+(\S+)\s+\d+\s+([\d.]+)\s+\[([\d.]+), ([\d.]+)\]", line)
        if m:
            rows[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return rows


def parse_test_ci():
    rows, group = {}, None
    for line in (FINAL / "results.txt").read_text().splitlines():
        if line.startswith("== "):
            group = line.split()[1]
        m = re.match(r"\s+top-1 ([\d.]+) .*\[([\d.]+), ([\d.]+)\]", line)
        if m and group:
            rows[group] = tuple(float(x) for x in m.groups())
    return rows


def fig_results():
    val, test = parse_val_ci(), parse_test_ci()
    entries = []  # (label, group, point, lo, hi, is_test)
    for g in ["r50_crop_e15", "r50_crop_e30", "r50_full_e15", "r50_full_e30",
              "r18_scratch_e100", "r18_scratch_e300"]:
        entries.append((f"{GROUP_LABEL[g]}", g, *val[g], False))
    for g in ["r50_crop_e15", "r18_scratch_e100"]:
        entries.append((f"{GROUP_LABEL[g]}", g, *test[g], True))

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ys = []
    y = 0
    for i, (label, g, p, lo, hi, is_test) in enumerate(entries):
        if i == 6:
            y += 0.8  # gap between validation and test blocks
        ys.append(y)
        c = MODEL_COLOR[family(g)]
        ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(p, y, "o", ms=8, color=c, mec="white", mew=2, zorder=3)
        ax.text(hi + 1.5, y, f"{p:.1f}", va="center", fontsize=8, color=TEXT)
        y += 1
    ax.set_yticks(ys, [e[0] for e in entries])
    ax.invert_yaxis()
    ax.axvline(100 / 15, color=TEXT2, ls="--", lw=1)
    ax.text(100 / 15 + 0.8, ys[0], "azar", fontsize=8, color=TEXT2, va="center")
    ax.set_xlim(0, 85)
    ax.set_xlabel("top-1 sobre animales no vistos (%), con IC 95% por bootstrap sobre animales")
    ax.grid(axis="y", visible=False)
    # block labels
    ax.text(-0.36, (ys[0] + ys[5]) / 2, "validación\n(15 animales)", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=8, color=TEXT2)
    ax.text(-0.36, (ys[6] + ys[7]) / 2, "test\n(16 animales)", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=8, color=TEXT2)
    handles = [plt.Line2D([], [], color=MODEL_COLOR[k], marker="o", lw=2, ms=7, mec="white", mew=1.5,
                          label=MODEL_LABEL[k]) for k in ("r50", "r18")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    fig.savefig(OUT / "results_ci.png")
    plt.close(fig)


# ---------------------------------------------------------------- 2. GZSL curves
def curve_for(group, unseen_split, grid):
    curves = []
    for s in SEEDS:
        r = SWEEP / f"{group}_s{s}"
        table = load_table(ROOT, yaml.safe_load(open(r / "config.yaml")))
        zs = np.load(r / "preds_last_val_seen.npz")
        zu = np.load(r / f"preds_last_{unseen_split}.npz")
        _, accs = gzsl_curve(table, zs, zu)
        curves.append(np.array([accs(g) for g in grid]))
    return np.mean(curves, 0)


def fig_gzsl():
    import json
    protocol = json.load(open(FINAL / "protocol.json"))
    grid = np.concatenate([[-np.inf], np.linspace(-20, 60, 321), [np.inf]])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for ax, split, title in zip(axes, ["val_unseen", "test_unseen"],
                                ["validación (no vistos = val_unseen)", "test (no vistos = test_unseen)"]):
        for g in ["r50_crop_e15", "r18_scratch_e100"]:
            c = MODEL_COLOR[family(g)]
            cur = 100 * curve_for(g, split, grid)
            ax.plot(cur[:, 1], cur[:, 0], color=c, lw=2, label=MODEL_LABEL[family(g)])
            i0 = int(np.argmin(np.abs(np.nan_to_num(grid, posinf=1e9, neginf=-1e9))))
            gstar = np.mean([protocol["runs"][f"{g}_s{s}"]["gamma_val"] for s in SEEDS])
            ib = int(np.argmin(np.abs(np.nan_to_num(grid, posinf=1e9, neginf=-1e9) - gstar)))
            ax.plot(cur[i0, 1], cur[i0, 0], "o", ms=8, mfc="white", mec=c, mew=2, zorder=3)
            ax.plot(cur[ib, 1], cur[ib, 0], "o", ms=8, color=c, mec="white", mew=2, zorder=3)
        ax.set_title(title, fontsize=9, color=TEXT)
        ax.set_xlabel("top-1 en animales no vistos (%)")
        ax.set_xlim(-2, 102)
        ax.set_ylim(-2, 102)
    axes[0].set_ylabel("top-1 en animales vistos (%)")
    marks = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec=TEXT2, mew=2, label="γ = 0"),
             plt.Line2D([], [], ls="", marker="o", ms=7, color=TEXT2, mec="white", mew=1.5,
                        label="γ* (elegido en validación)")]
    lines = [plt.Line2D([], [], color=MODEL_COLOR[k], lw=2, label=MODEL_LABEL[k]) for k in ("r50", "r18")]
    axes[1].legend(handles=lines + marks, loc="upper right", fontsize=7.5)
    fig.suptitle("Zero-shot generalizado sobre los 99 animales: restar γ a los animales vistos",
                 fontsize=9.5, color=TEXT, y=1.02)
    fig.savefig(OUT / "gzsl.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. per-animal test accuracy
def fig_per_animal():
    rows = list(csv.DictReader(open(FINAL / "per_animal.csv")))
    acc = {(r["group"], r["animal"]): 100 * float(r["acc"]) for r in rows}
    animals = sorted({r["animal"] for r in rows}, key=lambda a: acc[("r50_crop_e15", a)])
    in1k = {"cavy", "lynx", "penguin"}
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    y = np.arange(len(animals))
    for a, yi in zip(animals, y):
        ax.plot([acc[("r18_scratch_e100", a)], acc[("r50_crop_e15", a)]], [yi, yi], color=GRID, lw=2, zorder=1)
    for g in ["r50_crop_e15", "r18_scratch_e100"]:
        ax.plot([acc[(g, a)] for a in animals], y, "o", ms=8, color=MODEL_COLOR[family(g)], mec="white",
                mew=2, zorder=3, label=MODEL_LABEL[family(g)])
    ax.set_yticks(y, [f"{a} *" if a in in1k else a for a in animals])
    ax.axvline(100 / 16, color=TEXT2, ls="--", lw=1)
    ax.set_xlim(-3, 103)
    ax.set_xlabel("top-1 entre los 16 animales de test (%), media de 3 semillas")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.text(0.99, -0.16, "* clase de ImageNet-1k   - - azar (6,25%)", transform=ax.transAxes,
            ha="right", fontsize=7.5, color=TEXT2)
    fig.savefig(OUT / "per_animal_test.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4-6. image panels
def stack(paths, out, labels):
    """Image strips one above the other, each with a row label on the left."""
    ims = [Image.open(p).convert("RGB") for p in paths]
    width_in = 10.0
    heights = [width_in * im.height / im.width for im in ims]
    fig, axes = plt.subplots(len(ims), 1, figsize=(width_in, sum(heights) + 0.15 * len(ims)),
                             gridspec_kw=dict(height_ratios=heights, hspace=0.08))
    for ax, im, label in zip(np.atleast_1d(axes), ims, labels):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(label, fontsize=10, color=TEXT, rotation=90, labelpad=6)
    fig.savefig(out)
    plt.close(fig)


def fig_images():
    sal = ROOT / "runs" / "resnet50_all_20261201-121213" / "saliency"
    shutil.copy(sal / "faithfulness_val_unseen" / "curves.png", OUT / "faithfulness.png")
    ex = "crayfish_767307787.jpg"
    stack([sal / "val_unseen" / "examples" / ex, sal / "val_unseen_layer3" / "examples" / ex],
          OUT / "saliency_layers.png", ["Grad-CAM, capa 4", "Grad-CAM, capa 3"])
    sheets = ROOT / "runs" / "audit_20261201-171348" / "sheets"
    stack([sheets / "pony__horns.jpg", sheets / "seasnake__stripes.jpg"], OUT / "audit_rise.png",
          ["poni: cuernos (la tabla dice 0)", "serpiente marina: rayas (la tabla dice 1)"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_results()
    fig_gzsl()
    fig_per_animal()
    fig_images()
    print("written:", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
