"""Resolve the scientific names in data/annotations/zoo_taxa.csv to iNaturalist
taxon ids, writing data/annotations/zoo_taxa_resolved.csv for review.

A row is flagged (`ok`=0) when the matched name differs from the requested one
or when there are few observations with photos.

Usage: uv run python scripts/resolve_taxa.py
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inat  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "data" / "annotations"
TABLE = ROOT / "data" / "processed" / "zoo_visual.csv"
MIN_OBS = 300


def main():
    taxa = list(csv.DictReader(open(ANN / "zoo_taxa.csv")))
    table_names = {r["animal_name"] for r in csv.DictReader(open(TABLE))}
    names = {t["zoo_name"] for t in taxa}
    if table_names - names or names - table_names:
        sys.exit(f"missing taxa: {sorted(table_names - names)}; "
                 f"unknown animals: {sorted(names - table_names)}")

    out = []
    for t in taxa:
        res = inat.get("taxa", q=t["inat_taxon"], is_active="true", per_page=10)["results"]
        exact = [x for x in res if x["name"].lower() == t["inat_taxon"].lower()]
        best = exact[0] if exact else (res[0] if res else None)
        if best is None:
            row = dict(t, taxon_id="", matched_name="", rank="", observations=0, ok=0)
        else:
            obs = best.get("observations_count", 0)
            row = dict(t, taxon_id=best["id"], matched_name=best["name"], rank=best["rank"],
                       observations=obs, ok=int(bool(exact) and obs >= MIN_OBS))
        out.append(row)
        flag = "" if row["ok"] else "  <-- REVIEW"
        print(f"{t['zoo_name']:10s} {t['inat_taxon']:28s} -> {row['matched_name']:28s} "
              f"{row['rank']:12s} obs={row['observations']}{flag}")

    fields = list(out[0].keys())
    with open(ANN / "zoo_taxa_resolved.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"\n{sum(r['ok'] for r in out)}/{len(out)} ok")


if __name__ == "__main__":
    main()
