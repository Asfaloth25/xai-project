"""Re-download exactly the photos listed in data/images/<animal>/meta.csv.

download_images.py *searches* iNaturalist, so running it on another machine
could pick different photos, and detections.csv and earlier runs refer to the
current ones. This script only downloads the URLs already recorded in the
meta.csv files (tracked in git), so every machine gets the same dataset.
Photos already on disk are skipped, so it can be re-run after an interruption.

Usage:
  uv run python scripts/fetch_images.py                  # all animals
  uv run python scripts/fetch_images.py --animals lion   # a subset
"""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data" / "images"
HEADERS = {"User-Agent": "xai-animal-attributes/0.1 (academic research project)"}


def fetch(session, url, dest):
    for attempt in range(4):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200 and r.content:
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return None
            if r.status_code in (403, 404):
                return (f"HTTP {r.status_code}: removed from iNaturalist; copy it from a "
                        "machine that has it, or commit it with `git add -f`")
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(2 * (attempt + 1))
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animals", nargs="*", help="subset of animals (default: all)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    metas = sorted(IMAGES.glob("*/meta.csv"))
    if args.animals:
        metas = [m for m in metas if m.parent.name in args.animals]
    if not metas:
        sys.exit(f"no meta.csv found under {IMAGES} (did you git pull?)")

    todo = []
    total = 0
    for meta in metas:
        for row in csv.DictReader(open(meta)):
            total += 1
            dest = meta.parent / row["file"]
            if not dest.exists():
                todo.append((row["url"], dest))
    print(f"{total} photos listed, {total - len(todo)} already on disk, {len(todo)} to download")

    session = requests.Session()
    session.headers.update(HEADERS)
    failed = []
    start = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, session, url, dest): (url, dest) for url, dest in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            err = fut.result()
            if err:
                failed.append((futures[fut][1], err))
            if i % 500 == 0 or i == len(todo):
                rate = i / (time.monotonic() - start)
                eta = (len(todo) - i) / rate if rate else 0
                print(f"  {i}/{len(todo)}  {rate:.0f} photos/s  ~{eta / 60:.1f} min left", flush=True)

    if failed:
        print(f"\n{len(failed)} photos failed (re-run to retry):")
        for dest, err in failed[:20]:
            print(f"  {dest.relative_to(ROOT)}: {err}")
        sys.exit(1)
    print("done: all photos present")


if __name__ == "__main__":
    main()
