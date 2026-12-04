"""Figures for the report -> report/figures/.

  results_ci.png      top-1 on unseen animals with 95% bootstrap CIs (validation sweep + final test)
  gzsl.png            seen vs unseen accuracy as gamma varies (calibrated stacking)
  per_animal_test.png per-animal top-1 on the 16 test animals, both final models
  faithfulness.png    deletion / insertion curves (copied from scripts/deletion_test.py)
  saliency_layers.png same photo, Grad-CAM at layer4 vs layer3
  audit_rise.png      two audit RISE sheets (pony horns, sea snake stripes)
  ext_paired.png      more training animals: paired top-1 difference vs the original table, val and test
  ext_per_animal.png  per-animal top-1 on the 16 test animals with each table
  llm_agreement.png   Claude vs table agreement per attribute (99 Zoo animals)
  intervention.png    test-time intervention: top-1 vs attributes corrected (scripts/intervention.py)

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


# ---------------------------------------------------------------- 7. more training animals
EXT_LABEL = {"r50_ext68llm_e15": "68 animales\netiquetas de Claude", "r50_ext150_e15": "150 animales",
             "r50_ext300_e15": "300 animales"}
DIFF_RE = r"\s+(?:PRIMARY|secondary)?\s*(r50_ext\w+?)\s+diff\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]"


def parse_diffs(path, pattern):
    rows = {}
    for line in path.read_text().splitlines():
        m = re.match(pattern, line)
        if m:
            rows[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return rows


def fig_ext_paired():
    test = parse_diffs(ROOT / "runs" / "final2" / "results.txt", DIFF_RE)
    # compare_tables.txt names variants by label; map them back to groups
    val, label_to_group = {}, {"68llm (Claude labels)": "r50_ext68llm_e15", "150 animals": "r50_ext150_e15",
                                "300 animals": "r50_ext300_e15"}
    model = None
    for line in (ROOT / "runs" / "sweep2" / "compare_tables.txt").read_text().splitlines():
        if line.startswith("ResNet"):
            model = line.split(":")[0]
        m = re.match(r"\s+(.+?)\s{2,}[\d.]+\s+diff\s+([+-][\d.]+)\s+\[([+-][\d.]+), ([+-][\d.]+)\]", line)
        if m and model == "ResNet-50":
            val[label_to_group[m.group(1)]] = tuple(float(x) for x in m.groups()[1:])
    groups = list(EXT_LABEL)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.axhline(0, color=TEXT2, lw=1)
    for k, (name, rows, color) in enumerate((("validación (15 animales)", val, BLUE),
                                             ("test (16 animales)", test, ORANGE))):
        x = np.arange(len(groups)) + (k - 0.5) * 0.22
        d = np.array([rows[g][0] for g in groups])
        lo = np.array([rows[g][1] for g in groups])
        hi = np.array([rows[g][2] for g in groups])
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", ms=7, color=color, ecolor=color, elinewidth=2,
                    capsize=0, mec="white", mew=1.5, label=name, zorder=3)
        for xi, di in zip(x, d):  # validation labels to the left, test labels to the right
            ax.text(xi + (0.07 if k else -0.07), di, f"{di:+.1f}", va="center",
                    ha="left" if k else "right", fontsize=8, color=TEXT)
    ax.set_xticks(np.arange(len(groups)), [EXT_LABEL[g] for g in groups])
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylabel("diferencia de top-1 frente a\nla tabla original (puntos)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2)
    ax.grid(axis="x", visible=False)
    fig.text(0.0, -0.06, "ResNet-50, 3 semillas. Barras: IC 95% bootstrap pareado por animal. "
             "El modelo base es la ResNet-50 con la tabla original (68 animales).", fontsize=7.5, color=TEXT2)
    fig.savefig(OUT / "ext_paired.png")
    plt.close(fig)


def fig_ext_per_animal():
    from matplotlib.colors import LinearSegmentedColormap
    acc = {}
    for r in csv.DictReader(open(ROOT / "runs" / "final2" / "per_animal.csv")):
        acc.setdefault(r["animal"], {})[r["group"].split()[-1]] = 100 * float(r["acc"])
    cols = ["r50_crop_e15", *EXT_LABEL]
    labels = ["original\n(68)", "68, etiquetas\nde Claude", "150\nanimales", "300\nanimales"]
    animals = sorted(acc, key=lambda a: acc[a]["r50_ext300_e15"] - acc[a]["r50_crop_e15"], reverse=True)
    m = np.array([[acc[a][c] for c in cols] for a in animals])
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(4.6, 5.6))
    im = ax.imshow(m, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if m[i, j] > 55 else TEXT)
    ax.set_xticks(range(len(cols)), labels, fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(animals)), animals)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(animals)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("top-1 en test (%)")
    cb.outline.set_visible(False)
    fig.text(0.0, 0.03, "Ordenados por la ganancia de la tabla 300 sobre la original.\n"
             "ResNet-50, media de 3 semillas, entre los 16 animales de test.", fontsize=7.5, color=TEXT2)
    fig.savefig(OUT / "ext_per_animal.png")
    plt.close(fig)


def fig_llm_agreement():
    from annotate_wikipedia import ZOO_BOOL
    rows = []
    text = (ROOT / "data" / "annotations" / "llm" / "zoo_agreement.txt").read_text()
    for line in text.split("Per attribute", 1)[1].splitlines()[1:]:
        m = re.match(r"\s+(\w+)\s+([\d.]+)%\s+kappa\s+([-\d.na]+)\s+(\d+) ->\s+(\d+)", line)
        if m:
            rows.append((m.group(1), float(m.group(2)), int(m.group(4)), int(m.group(5))))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(6.2, 7.6))
    y = np.arange(len(rows))
    colors = [BLUE if r[0] in ZOO_BOOL else ORANGE for r in rows]
    ax.scatter([r[1] for r in rows], y, s=34, c=colors, edgecolors="white", linewidths=1, zorder=3)
    for yi, (name, agree, t1, l1) in zip(y, rows):
        ax.text(agree + 0.8, yi, f"{agree:.0f}%   ({t1}→{l1})", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(70, 108)
    ax.set_xticks(range(70, 101, 5))
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("acuerdo entre Claude y la tabla (% de los 99 animales)")
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    dot = dict(marker="o", ls="", ms=7, mec="white")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="atributo de Zoo (UCI)", **dot),
                       Line2D([], [], color=ORANGE, label="atributo visual (AwA2 o manual)", **dot)],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.text(0.0, -0.02, "Entre paréntesis: nº de animales con el atributo en la tabla → según Claude. "
             "El eje empieza en 70%.", fontsize=7.5, color=TEXT2)
    fig.savefig(OUT / "llm_agreement.png")
    plt.close(fig)


def fig_intervention():
    curves = {}
    for r in csv.DictReader(open(ROOT / "runs" / "intervention" / "curves.csv")):
        curves.setdefault(r["model"], {}).setdefault(r["strategy"], []).append(100 * float(r["top1"]))
    style = {"decision": (BLUE, "el que más pesa en la decisión"),
             "uncertainty": (ORANGE, "el más dudoso (p más cerca de 0,5)"),
             "random": ("#00b894", "al azar")}
    fig, axes = plt.subplots(1, len(curves), figsize=(8.6, 3.2), sharey=True)
    for ax, (model, by_s) in zip(axes, curves.items()):
        for strat, (color, label) in style.items():
            y = by_s[strat]
            ax.plot(range(len(y)), y, color=color, lw=2, marker="o", ms=4, mec="white", label=label)
        ax.text(0.3, by_s["decision"][0] - 2, f"{by_s['decision'][0]:.0f}", va="top", fontsize=8, color=TEXT)
        for k in (1, 3):
            ax.text(k - 0.25, by_s["decision"][k] + 1, f"{by_s['decision'][k]:.0f}", ha="right", va="bottom",
                    fontsize=8, color=TEXT)
        ax.set_title(model, fontsize=9, color=TEXT)
        ax.set_xticks(range(0, 11, 2))
        ax.set_xlabel("atributos corregidos")
        ax.set_ylim(20, 102)
    axes[0].set_ylabel("top-1 en test (%)")
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.6, 1.1), ncol=3, title="atributo que se corrige primero",
                   title_fontsize=8)
    fig.text(0.0, -0.08, "Simulación con un usuario que conoce la tabla: cada atributo examinado se fija a su valor real. "
             "Ranking entre los 16 animales de test, media de 3 semillas.", fontsize=7.5, color=TEXT2)
    fig.savefig(OUT / "intervention.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_results()
    fig_gzsl()
    fig_per_animal()
    fig_images()
    fig_ext_paired()
    fig_ext_per_animal()
    fig_llm_agreement()
    fig_intervention()
    print("written:", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
