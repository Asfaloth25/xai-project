"""Build data/processed/zoo_visual.csv: the UCI Zoo table extended with visual
attributes taken from Animals with Attributes 2 (AwA2).

Sources, per animal (column `visual_source`):
  awa2        - exact AwA2 class, binary matrix copied as-is
  awa2_proxy  - closely related AwA2 class (e.g. pony -> horse)
  manual      - annotated by hand in data/annotations/zoo_visual_manual.csv
Values in AwA2's continuous matrix marked -1 (missing) must be resolved in
data/annotations/awa2_overrides.csv, otherwise the build fails.
Attributes in data/annotations/extra_attributes.txt do not exist in AwA2: for
awa2/awa2_proxy rows they are 0 unless set in awa2_overrides.csv.
Animals listed in data/annotations/excluded_animals.csv are dropped.

Usage: python scripts/build_zoo_visual.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
ANN = ROOT / "data" / "annotations"
OUT = ROOT / "data" / "processed" / "zoo_visual.csv"

ZOO_COLS = ["hair", "feathers", "eggs", "milk", "airborne", "aquatic", "predator",
            "toothed", "backbone", "breathes", "venomous", "fins", "legs", "tail",
            "domestic", "catsize"]
ZOO_TYPES = {1: "mammal", 2: "bird", 3: "reptile", 4: "fish", 5: "amphibian",
             6: "insect", 7: "invertebrate"}


def read_list(path):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def load_awa2():
    d = RAW / "awa2"
    classes = [l.split()[1] for l in open(d / "classes.txt")]
    preds = [l.split()[1] for l in open(d / "predicates.txt")]
    binary = [list(map(int, l.split())) for l in open(d / "predicate-matrix-binary.txt")]
    cont = [list(map(float, l.split())) for l in open(d / "predicate-matrix-continuous.txt")]
    return classes, preds, binary, cont


def main():
    awa2_attrs = read_list(ANN / "visual_attributes.txt")
    extra = read_list(ANN / "extra_attributes.txt")
    visual = awa2_attrs + extra
    classes, preds, binary, cont = load_awa2()
    missing_attrs = [a for a in awa2_attrs if a not in preds]
    if missing_attrs:
        sys.exit(f"Attributes not in AwA2: {missing_attrs}")
    clash = [a for a in extra if a in preds or a in awa2_attrs]
    if clash:
        sys.exit(f"Extra attributes already exist in AwA2: {clash}")

    mapping = {r["zoo_name"]: r for r in csv.DictReader(open(ANN / "zoo_awa2_mapping.csv"))}
    overrides = {}
    for r in csv.DictReader(open(ANN / "awa2_overrides.csv")):
        if r["attribute"] not in visual:
            sys.exit(f"Override for unknown attribute: {r['zoo_name']}.{r['attribute']}")
        overrides[(r["zoo_name"], r["attribute"])] = int(r["value"])
    manual = {}
    for r in csv.DictReader(open(ANN / "zoo_visual_manual.csv")):
        pos = r["positive_attributes"].split()
        bad = [a for a in pos if a not in visual]
        if bad:
            sys.exit(f"{r['zoo_name']}: unknown attributes {bad}")
        manual[r["zoo_name"]] = {a: int(a in pos) for a in visual}

    both = set(mapping) & set(manual)
    if both:
        sys.exit(f"Animals both mapped and manually annotated: {sorted(both)}")

    zoo_rows = list(csv.reader(open(RAW / "zoo" / "zoo.data")))
    zoo_names = {r[0] for r in zoo_rows}
    excluded = {r["zoo_name"] for r in csv.DictReader(open(ANN / "excluded_animals.csv"))}
    if excluded - zoo_names:
        sys.exit(f"Excluded animals not in Zoo: {sorted(excluded - zoo_names)}")
    zoo_rows = [r for r in zoo_rows if r[0] not in excluded]
    unknown = (set(mapping) | set(manual)) - zoo_names
    if unknown:
        sys.exit(f"Annotated animals not in Zoo: {sorted(unknown)}")

    out_rows, errors = [], []
    for r in zoo_rows:
        name = r[0]
        if name in mapping:
            m = mapping[name]
            ci = classes.index(m["awa2_class"])
            # Attributes AwA2 lacks: 0 unless overridden.
            vals = {a: overrides.get((name, a), 0) for a in extra}
            for a in awa2_attrs:
                pi = preds.index(a)
                if (name, a) in overrides:
                    vals[a] = overrides[(name, a)]
                elif cont[ci][pi] < 0:
                    errors.append(f"{name}.{a}: AwA2 value missing, add an override")
                else:
                    vals[a] = binary[ci][pi]
            source = "awa2" if m["match"] == "exact" else "awa2_proxy"
        elif name in manual:
            vals, source = manual[name], "manual"
        else:
            errors.append(f"{name}: no visual annotation")
            continue
        t = int(r[17])
        out_rows.append([name] + r[1:17] + [vals[a] for a in visual]
                        + [t, ZOO_TYPES[t], source])
    if errors:
        sys.exit("\n".join(errors))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["animal_name"] + ZOO_COLS + visual + ["type", "type_name", "visual_source"])
        w.writerows(out_rows)
    print(f"Wrote {len(out_rows)} rows x {len(ZOO_COLS) + len(visual)} attributes to {OUT}")


if __name__ == "__main__":
    main()
