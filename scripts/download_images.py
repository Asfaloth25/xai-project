"""Download licensed photos for each animal from iNaturalist.

Images go to data/images/<animal>/<photo_id>.jpg with a per-animal meta.csv
(license, attribution, observation, observer...). Re-running resumes: photos
already on disk are kept and counted.

Selection rules:
- photo licenses: CC0, CC BY, CC BY-SA, CC BY-NC, CC BY-NC-SA (no ND: we resize
  and crop). NC licenses are fine for this non-commercial academic project.
- wild animals: research-grade, non-captive observations only.
  domestic animals (`captive`=1 in zoo_taxa.csv): research or casual, captive allowed.
- one photo per observation and at most --max-per-user photos per observer,
  for diversity.

Usage:
  uv run python scripts/download_images.py                    # all animals
  uv run python scripts/download_images.py --animals lion duck --per-animal 5
  uv run python scripts/download_images.py --new                # extra species (select_species.py)
"""
import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inat  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TAXA = ROOT / "data" / "annotations" / "zoo_taxa_resolved.csv"
NEW = ROOT / "data" / "annotations" / "new_animals.csv"
IMAGES = ROOT / "data" / "images"
LICENSES = ["cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"]
META_FIELDS = ["animal_name", "file", "photo_id", "observation_id", "taxon_name",
               "quality_grade", "captive", "license", "attribution", "observer", "url"]
MAX_PAGES = 15


def load_meta(path):
    return list(csv.DictReader(open(path))) if path.exists() else []


def fetch_animal(t, per_animal, max_per_user, size):
    name = t["zoo_name"]
    out_dir = IMAGES / name
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.csv"
    meta = [m for m in load_meta(meta_path) if (out_dir / m["file"]).exists()]
    have_obs = {m["observation_id"] for m in meta}
    per_user = Counter(m["observer"] for m in meta)

    captive = t["captive"] == "1"
    params = dict(taxon_id=t["taxon_id"], photos="true", photo_license=",".join(LICENSES),
                  quality_grade="research,casual" if captive else "research",
                  per_page=200, order_by="id", order="desc")
    if not captive:
        params["captive"] = "false"

    id_below, pages = None, 0
    while len(meta) < per_animal and pages < MAX_PAGES:
        if id_below:
            params["id_below"] = id_below
        results = inat.get("observations", **params)["results"]
        pages += 1
        if not results:
            break
        id_below = results[-1]["id"]
        for obs in results:
            if len(meta) >= per_animal:
                break
            oid, user = str(obs["id"]), obs["user"]["login"]
            if oid in have_obs or per_user[user] >= max_per_user:
                continue
            photo = next((p for p in obs.get("photos", [])
                          if (p.get("license_code") or "") in LICENSES), None)
            if photo is None:
                continue
            url = photo["url"].replace("/square.", f"/{size}.")
            fname = f"{photo['id']}.jpg"
            try:
                inat.download(url, out_dir / fname)
            except Exception as e:  # noqa: BLE001 - skip broken photos, keep going
                print(f"  skip {url}: {e}")
                continue
            time.sleep(0.2)
            meta.append(dict(animal_name=name, file=fname, photo_id=photo["id"],
                             observation_id=oid, taxon_name=obs["taxon"]["name"],
                             quality_grade=obs["quality_grade"], captive=obs.get("captive", ""),
                             license=photo["license_code"], attribution=photo.get("attribution", ""),
                             observer=user, url=url))
            have_obs.add(oid)
            per_user[user] += 1

    with open(meta_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=META_FIELDS)
        w.writeheader()
        w.writerows(meta)
    return len(meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", nargs="*", help="subset of zoo names (default: all)")
    ap.add_argument("--per-animal", type=int, default=120)
    ap.add_argument("--max-per-user", type=int, default=5)
    ap.add_argument("--size", default="medium", choices=["small", "medium", "large"],
                    help="iNat photo size (medium = 500 px on the long side)")
    ap.add_argument("--new", action="store_true",
                    help="the extra species of data/annotations/new_animals.csv instead of the Zoo animals")
    args = ap.parse_args()

    if args.new:  # wild species only (select_species.py uses captive=false)
        taxa = [dict(zoo_name=r["animal_name"], taxon_id=r["taxon_id"], captive="0")
                for r in csv.DictReader(open(NEW))]
    else:
        taxa = list(csv.DictReader(open(TAXA)))
    if args.animals:
        unknown = set(args.animals) - {t["zoo_name"] for t in taxa}
        if unknown:
            sys.exit(f"unknown animals: {sorted(unknown)}")
        taxa = [t for t in taxa if t["zoo_name"] in args.animals]

    short = []
    for t in taxa:
        n = fetch_animal(t, args.per_animal, args.max_per_user, args.size)
        print(f"{t['zoo_name']:10s} {n:4d} images")
        if n < args.per_animal:
            short.append((t["zoo_name"], n))
    if short:
        print("\nBelow target:", ", ".join(f"{a} ({n})" for a, n in short))


if __name__ == "__main__":
    main()
