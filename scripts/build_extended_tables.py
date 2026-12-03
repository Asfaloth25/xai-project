"""Tables and splits for the "more training animals" experiment.

  zoo_visual_150.csv   68 Zoo training animals (current table) + 82 new species (Claude labels)
  zoo_visual_300.csv   68 + 231 new species
  zoo_visual_68llm.csv control: the same 68 training animals, but with Claude's labels,
                       to separate "more animals" from "different annotator"

In every table the 31 held-out animals (val_unseen, test_unseen) keep their
current rows, so the ranking targets and the evaluation are identical across
tables. New species are always `train`. Matching animal_splits_<name>.csv files
are written next to the tables.

Usage: uv run python scripts/build_extended_tables.py
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
ANN = ROOT / "data" / "annotations"
GROUP_TYPE = {"mammal": "mammal", "bird": "bird", "reptile": "reptile", "fish": "fish",
              "shark_ray": "fish", "amphibian": "amphibian", "insect": "insect",
              "arachnid": "invertebrate", "mollusc": "invertebrate", "crustacean": "invertebrate",
              "echinoderm_cnidarian": "invertebrate"}
TYPE_ID = {"mammal": 1, "bird": 2, "reptile": 3, "fish": 4, "amphibian": 5, "insect": 6, "invertebrate": 7}


def read(path):
    with open(path) as f:
        r = csv.DictReader(f)
        return r.fieldnames, list(r)


def llm_row(cols, llm, animal, type_name):
    row = {c: llm[c] for c in cols if c in llm}
    row.update(animal_name=animal, type=TYPE_ID[type_name], type_name=type_name, visual_source="llm")
    return row


def write(name, cols, rows, splits):
    with open(PROC / f"zoo_visual_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(PROC / f"animal_splits_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["animal_name", "type_name", "split"])
        for animal in sorted(splits):
            w.writerow([animal, *splits[animal]])
    n_train = sum(s == "train" for _, s in splits.values())
    print(f"{name:6s} {len(splits):3d} animals ({n_train} train), {len(rows)} rows")


def main():
    cols, table = read(PROC / "zoo_visual.csv")
    _, split_rows = read(PROC / "animal_splits.csv")
    split = {r["animal_name"]: (r["type_name"], r["split"].strip()) for r in split_rows}
    new = {r["animal_name"]: r for r in read(ANN / "new_animals.csv")[1]}
    llm_new = {r["animal_name"]: r for r in read(ANN / "llm" / "new.csv")[1]}
    llm_zoo = {r["animal_name"]: r for r in read(ANN / "llm" / "zoo.csv")[1]}
    missing = sorted(set(new) - set(llm_new))
    if missing:
        raise SystemExit(f"no Claude annotation for: {', '.join(missing)}")

    for name, max_tier in (("150", 150), ("300", 300)):
        rows, splits = list(table), dict(split)
        for animal, r in new.items():
            if int(r["tier"]) <= max_tier:
                t = GROUP_TYPE[r["group"]]
                rows.append(llm_row(cols, llm_new[animal], animal, t))
                splits[animal] = (t, "train")
        write(name, cols, rows, splits)

    rows = []
    for r in table:
        if split[r["animal_name"]][1] == "train":
            if any(x["animal_name"] == r["animal_name"] for x in rows):
                continue  # frog: two table rows, one Claude row
            rows.append(llm_row(cols, llm_zoo[r["animal_name"]], r["animal_name"], r["type_name"]))
        else:
            rows.append(r)
    write("68llm", cols, rows, dict(split))


if __name__ == "__main__":
    main()
