"""Pick new training animals (species) from iNaturalist, for the "more seen animals" experiment.

Rules:
- enough photos: >= MIN_OBS research-grade, non-captive observations with a
  reusable license (we keep 120 photos after filters, one per observation);
- an English Wikipedia article (the attribute annotation reads it);
- no leakage towards held-out animals: nothing inside the FAMILY of a val/test
  animal (or inside the val/test taxon itself when it is broader than a family,
  e.g. Siphonaptera for `flea`). Genus level was not enough: it let in the grey
  seal next to `seal`, roe deer next to `reindeer`, wild turkey next to `pheasant`;
- no duplicates of existing Zoo animals: nothing inside any Zoo taxon;
- diversity: at most 1 species per genus and 2 per family, with quotas per group
  close to the Zoo composition.

The order inside each group is shuffled with a fixed seed; the first ones form
the 150-animal tier (68 + 82 new), all of them the 300-animal tier (68 + 232).

Output: data/annotations/new_animals.csv
(animals removed by hand afterwards are listed in data/annotations/new_animals_excluded.csv)
Usage:  uv run python scripts/select_species.py
"""
import csv
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inat  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANN = ROOT / "data" / "annotations"
OUT = ANN / "new_animals.csv"
LICENSES = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
MIN_OBS = 600
SEED = 23

# group -> (iNat filter, quota for the 300 tier). Sums to 232.
GROUPS = {
    "mammal": (dict(iconic_taxa="Mammalia"), 90),
    "bird": (dict(iconic_taxa="Aves"), 46),
    "reptile": (dict(iconic_taxa="Reptilia"), 15),
    "fish": (dict(iconic_taxa="Actinopterygii"), 24),
    "shark_ray": (dict(taxon_id=47273), 6),          # Elasmobranchii
    "amphibian": (dict(iconic_taxa="Amphibia"), 12),
    "insect": (dict(iconic_taxa="Insecta"), 20),
    "arachnid": (dict(iconic_taxa="Arachnida"), 5),
    "mollusc": (dict(iconic_taxa="Mollusca"), 6),
    "crustacean": (dict(taxon_id=47187), 4),         # Malacostraca
    "echinoderm_cnidarian": (dict(taxon_id="47549,47534"), 4),
}
TIER150 = 82


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def taxon_with_ancestors(tid):
    return inat.get(f"taxa/{tid}")["results"][0]


def exclusion_roots():
    taxa = list(csv.DictReader(open(ANN / "zoo_taxa_resolved.csv")))
    split = {r["animal_name"]: r["split"].strip()
             for r in csv.DictReader(open(ROOT / "data" / "processed" / "animal_splits.csv"))}
    roots = {}
    for t in taxa:
        tid = int(t["taxon_id"])
        held_out = split.get(t["zoo_name"]) in ("val_unseen", "test_unseen")
        if held_out and t["rank"] in ("species", "genus", "subfamily", "tribe"):
            full = taxon_with_ancestors(tid)
            family = next(a for a in full["ancestors"] if a["rank"] == "family")
            roots[family["id"]] = f"family of held-out {t['zoo_name']}"
        roots.setdefault(tid, f"zoo animal {t['zoo_name']}")
    return roots


def family_genus(taxon):
    anc = {a["rank"]: a["id"] for a in taxon.get("ancestors", [])}
    return anc.get("family"), anc.get("genus")


def main():
    roots = exclusion_roots()
    print(f"{len(roots)} excluded subtrees")
    existing = {r["zoo_name"] for r in csv.DictReader(open(ANN / "zoo_taxa_resolved.csv"))}
    rng = random.Random(SEED)
    rows, used_names = [], set(existing)

    for group, (flt, quota) in GROUPS.items():
        res = inat.get("observations/species_counts", quality_grade="research", captive="false",
                       photo_license=LICENSES, per_page=500, **flt)["results"]
        cands = []
        for r in res:
            t = r["taxon"]
            if r["count"] < MIN_OBS or not t.get("wikipedia_url") or t.get("rank") != "species":
                continue
            if t["id"] in roots or roots.keys() & set(t.get("ancestor_ids") or []):
                continue
            cands.append((r["count"], t))
        picked, per_family, genera = [], {}, set()
        for count, t in cands:  # already sorted by count, descending
            if len(picked) >= quota:
                break
            full = taxon_with_ancestors(t["id"])
            fam, gen = family_genus(full)
            if gen in genera or per_family.get(fam, 0) >= 2:
                continue
            name = slug(t.get("preferred_common_name") or t["name"])
            if name in used_names:
                name = slug(t["name"])
            used_names.add(name)
            genera.add(gen)
            per_family[fam] = per_family.get(fam, 0) + 1
            picked.append(dict(animal_name=name, scientific_name=t["name"], taxon_id=t["id"],
                               group=group, family_id=fam, genus_id=gen, observations=count,
                               wikipedia_url=t["wikipedia_url"]))
        print(f"{group:22s} {len(cands):4d} candidates -> {len(picked)}/{quota}", flush=True)
        rng.shuffle(picked)
        rows += picked

    # 150 tier: proportional share of each group, in the shuffled order
    total = len(rows)
    sizes = {g: sum(r["group"] == g for r in rows) for g in GROUPS}
    share = {g: TIER150 * n / total for g, n in sizes.items()}
    k = {g: int(v) for g, v in share.items()}
    for g in sorted(share, key=lambda g: share[g] - k[g], reverse=True)[:TIER150 - sum(k.values())]:
        k[g] += 1  # largest remainder, so the tier has exactly TIER150 animals
    for group in GROUPS:
        for i, r in enumerate(r for r in rows if r["group"] == group):
            r["tier"] = 150 if i < k[group] else 300
    n150 = sum(r["tier"] == 150 for r in rows)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{total} new animals ({n150} in the 150 tier) -> {OUT}")


if __name__ == "__main__":
    main()
