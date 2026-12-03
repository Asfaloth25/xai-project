"""How well do Claude's Wikipedia-based annotations agree with the current table?

Compares data/annotations/llm/zoo.csv (+ zoo_evidence.jsonl) with
data/processed/zoo_visual.csv on the 99 Zoo animals:
  - overall agreement and Cohen's kappa, per attribute group (Zoo / visual);
  - per attribute, sorted from worst to best;
  - by where the table value came from (Zoo, AwA2, manual) and by where Claude's
    value came from (the article or general knowledge);
  - legs agreement;
  - every disagreement on visual attributes, for review (disagreements.csv).

Usage: uv run python scripts/compare_llm_annotations.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from annotate_wikipedia import VISUAL, ZOO_BOOL  # noqa: E402

LLM = ROOT / "data" / "annotations" / "llm"


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    table = {}
    for r in csv.DictReader(open(ROOT / "data" / "processed" / "zoo_visual.csv")):
        table.setdefault(r["animal_name"], r)  # frog has two rows: keep the first
    ev = {json.loads(l)["animal_name"]: json.loads(l) for l in open(LLM / "zoo_evidence.jsonl")}
    animals = sorted(set(table) & set(ev))
    awa = {r["zoo_name"] for r in csv.DictReader(open(ROOT / "data" / "annotations" / "zoo_awa2_mapping.csv"))}

    def table_source(a, c):
        if c in ZOO_BOOL:
            return "Zoo"
        return "AwA2" if a in awa and c not in ("green", "pink", "silver") else "manual"

    pairs = []  # (animal, attr, table, llm, table_source, llm_source)
    for a in animals:
        for c in ZOO_BOOL + VISUAL:
            pairs.append((a, c, int(table[a][c]), int(ev[a][c]["value"]), table_source(a, c), ev[a][c]["source"]))

    lines = [f"{len(animals)} animals, {len(pairs)} (animal, attribute) pairs", ""]

    def block(title, sel):
        rows = [p for p in pairs if sel(p)]
        if not rows:
            return
        t, l = [p[2] for p in rows], [p[3] for p in rows]
        agree = np.mean(np.array(t) == np.array(l))
        lines.append(f"  {title:34s} n={len(rows):5d}  agreement {100 * agree:5.1f}%  kappa {kappa(t, l):.2f}"
                     f"  (table 1s {100 * np.mean(t):4.1f}%, Claude 1s {100 * np.mean(l):4.1f}%)")

    lines.append("Agreement")
    block("all", lambda p: True)
    block("Zoo attributes", lambda p: p[1] in ZOO_BOOL)
    block("visual attributes", lambda p: p[1] in VISUAL)
    block("visual, table from AwA2", lambda p: p[4] == "AwA2")
    block("visual, table from manual", lambda p: p[4] == "manual")
    block("Claude value from the article", lambda p: p[5] == "article")
    block("Claude value from knowledge", lambda p: p[5] == "knowledge")
    legs = np.mean([int(table[a]["legs"]) == ev[a]["legs"]["value"] for a in animals])
    lines += [f"  {'legs':34s} n={len(animals):5d}  agreement {100 * legs:5.1f}%", ""]

    lines.append("Per attribute (worst first): agreement, kappa, table 1s -> Claude 1s")
    per = defaultdict(list)
    for p in pairs:
        per[p[1]].append(p)
    for c in sorted(per, key=lambda c: np.mean([p[2] == p[3] for p in per[c]])):
        t, l = [p[2] for p in per[c]], [p[3] for p in per[c]]
        lines.append(f"  {c:10s} {100 * np.mean(np.array(t) == np.array(l)):5.1f}%  kappa {kappa(t, l):5.2f}"
                     f"  {sum(t):3d} -> {sum(l):3d}")
    text = "\n".join(lines)
    (LLM / "zoo_agreement.txt").write_text(text + "\n")
    with open(LLM / "zoo_disagreements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["animal", "attribute", "table", "claude", "table_source", "claude_source", "quote"])
        for a, c, t, l, ts, ls in pairs:
            if t != l and c in VISUAL:
                w.writerow([a, c, t, l, ts, ls, ev[a][c]["quote"]])
    print(text)


if __name__ == "__main__":
    main()
