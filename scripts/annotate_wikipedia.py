"""Annotate animals' attributes from their English Wikipedia article with Claude.

Each animal gets every table attribute (16 Zoo + 25 visual) plus legs, with the
evidence behind each value: `article` + a short quote, or `knowledge` when the
article does not say it (colours often are not written down).

Sets:
  zoo  - the 99 existing animals, to measure agreement with the current table
  new  - data/annotations/new_animals.csv (scripts/select_species.py)

Steps (run in order; each is resumable):
  uv run python scripts/annotate_wikipedia.py fetch   --set new   # Wikipedia text -> data/raw/wikipedia/
  uv run python scripts/annotate_wikipedia.py pilot   --set new --n 3   # a few synchronous calls, to check
  uv run python scripts/annotate_wikipedia.py submit  --set new   # one Message Batch (50% price)
  uv run python scripts/annotate_wikipedia.py collect --set new   # waits, then writes the CSV

Output: data/annotations/llm/<set>.csv (one row per animal, table columns) and
data/annotations/llm/<set>_evidence.jsonl (value, source and quote per attribute).
Needs Claude API credentials (ANTHROPIC_API_KEY or an `ant auth login` profile).
"""
import argparse
import csv
import json
import sys
import time
import urllib.parse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ANN = ROOT / "data" / "annotations"
WIKI = ROOT / "data" / "raw" / "wikipedia"
OUT = ANN / "llm"
MODEL = "claude-opus-5-5"
HEADERS = {"User-Agent": "xai-animal-attributes/0.1 (academic research project)"}

ZOO_BOOL = ["hair", "feathers", "eggs", "milk", "airborne", "aquatic", "predator", "toothed",
            "backbone", "breathes", "venomous", "fins", "tail", "domestic", "catsize"]
VISUAL = ["black", "white", "blue", "brown", "gray", "orange", "red", "yellow", "patches", "spots",
          "stripes", "toughskin", "bulbous", "lean", "hands", "hooves", "paws", "claws", "horns", "tusks",
          "longleg", "longneck", "green", "pink", "silver"]
LEGS = [0, 2, 4, 5, 6, 8]

DEFINITIONS = {
    "hair": "body covered with hair or fur",
    "feathers": "has feathers",
    "eggs": "reproduces by laying eggs; species that give birth to live young (including ovoviviparous ones) are 0",
    "milk": "feeds its young with milk",
    "airborne": "capable of active flight",
    "aquatic": "lives in water or spends much of its life in water (semi-aquatic counts)",
    "predator": "catches and eats other animals as a main part of its diet",
    "toothed": "has true teeth",
    "backbone": "is a vertebrate",
    "breathes": "breathes air (lungs or tracheae); animals that only use gills are 0",
    "venomous": "venomous or poisonous to touch/eat",
    "fins": "has fins or flippers",
    "tail": "has a visible tail",
    "domestic": "is a domesticated species (livestock, pet or working animal); wild species are 0",
    "catsize": "a typical adult is larger than a domestic cat",
    "black": "black covers a noticeable part of the body",
    "white": "white covers a noticeable part of the body",
    "blue": "blue covers a noticeable part of the body",
    "brown": "brown (including tan, rufous, bronze) covers a noticeable part of the body",
    "gray": "matte gray covers a noticeable part of the body",
    "orange": "orange covers a noticeable part of the body",
    "red": "red covers a noticeable part of the body",
    "yellow": "yellow (including golden) covers a noticeable part of the body",
    "green": "green (including olive) covers a noticeable part of the body",
    "pink": "pink covers a noticeable part of the body",
    "silver": "a shiny metallic silver sheen covers a noticeable part of the body (typically fish scales)",
    "patches": "large irregular areas of contrasting colour",
    "spots": "many small roundish marks of contrasting colour",
    "stripes": "stripes, bands or rings of contrasting colour",
    "toughskin": "thick tough skin or hide, armour, bony plates, heavy scales or a hard shell",
    "bulbous": "stout, rounded, heavy-bodied build",
    "lean": "slender, thin build",
    "hands": "grasping hands with fingers (e.g. primates, raccoons)",
    "hooves": "has hooves",
    "paws": "soft padded feet (e.g. cats, dogs, rodents)",
    "claws": "has claws or talons; pincers count as claws",
    "horns": "has horns or antlers",
    "tusks": "has tusks",
    "longleg": "legs long relative to the body",
    "longneck": "neck long relative to the body",
}

SYSTEM = f"""You annotate animals for a table of attributes used in a computer-vision study.
You receive the English Wikipedia article about one animal (a species, or a broader group
such as a genus or family). Describe the TYPICAL ADULT of that animal as it appears alive
in a photograph: natural live colours, not museum specimens or cooked food. If males and
females differ, describe the more commonly photographed form.

Put every value (true/false, and the number of legs) in `values`. In `evidence`, list
the attributes whose value the article supports, each with a short exact quote (at most
25 words) from the article; leave out the attributes the article does not mention, for
which you rely on general zoological knowledge.

Colour attributes are not exclusive: mark every colour that covers a noticeable part of the
body, not tiny details (a small red comb or a tiny eye ring does not count).

Legs: the number of limbs used for walking, as in the UCI Zoo dataset: mammals and reptiles 4
(apes 2), birds 2, insects 6, spiders and scorpions 8, starfish 5, fish and snakes 0. It must
be one of {LEGS}; if the real number is another one, choose the closest allowed value
(animals with more than 8 walking legs: 8).

Attribute definitions:
""" + "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items())


def schema():
    """Compact schema (a per-attribute object makes the grammar too large for the API):
    all values in one object, plus a list of quotes for the article-backed ones."""
    values = {k: {"type": "boolean"} for k in ZOO_BOOL + VISUAL}
    values["legs"] = {"type": "integer", "enum": LEGS}
    evidence = {"type": "object",
                "properties": {"attribute": {"type": "string", "enum": ZOO_BOOL + VISUAL + ["legs"]},
                               "quote": {"type": "string"}},
                "required": ["attribute", "quote"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"values": {"type": "object", "properties": values, "required": list(values),
                                      "additionalProperties": False},
                           "evidence": {"type": "array", "items": evidence}},
            "required": ["values", "evidence"], "additionalProperties": False}


def to_attributes(out):
    """{"values", "evidence"} -> {attribute: {value, source, quote}}."""
    quotes = {e["attribute"]: e["quote"] for e in out["evidence"]}
    return {k: {"value": v, "source": "article" if k in quotes else "knowledge", "quote": quotes.get(k, "")}
            for k, v in out["values"].items()}


# ---------------------------------------------------------------- animal lists
def animals(which):
    if which == "new":
        return [(r["animal_name"], r["wikipedia_url"]) for r in csv.DictReader(open(ANN / "new_animals.csv"))]
    # Zoo animals: Wikipedia redirects the scientific name of the resolved taxon to its article.
    excluded = {r["zoo_name"] for r in csv.DictReader(open(ANN / "excluded_animals.csv"))}
    return [(r["zoo_name"], "https://en.wikipedia.org/wiki/" + r["matched_name"].replace(" ", "_"))
            for r in csv.DictReader(open(ANN / "zoo_taxa_resolved.csv")) if r["zoo_name"] not in excluded]


def wiki_path(name):
    return WIKI / f"{name}.txt"


def fetch(which):
    WIKI.mkdir(parents=True, exist_ok=True)
    missing = []
    for name, url in animals(which):
        p = wiki_path(name)
        if p.exists():
            continue
        if not url:
            missing.append(name)
            continue
        title = urllib.parse.unquote(url.rsplit("/", 1)[-1])
        for attempt in range(6):
            r = requests.get("https://en.wikipedia.org/w/api.php", headers=HEADERS, timeout=60, params=dict(
                action="query", prop="extracts", explaintext=1, redirects=1, format="json", titles=title))
            if r.status_code != 429:
                break
            time.sleep(int(r.headers.get("retry-after", 0)) or 10 * (attempt + 1))
        r.raise_for_status()
        page = next(iter(r.json()["query"]["pages"].values()))
        text = page.get("extract") or ""
        if not text:
            missing.append(name)
            continue
        p.write_text(f"# {page.get('title', title)}\n\n{text}")
        time.sleep(1.0)
    n = len(animals(which))
    print(f"{n - len(missing)}/{n} articles in {WIKI}" + (f"; missing: {', '.join(missing)}" if missing else ""))


# ---------------------------------------------------------------- requests
def params(name):
    article = wiki_path(name).read_text()
    return dict(
        model=MODEL, max_tokens=16000, system=SYSTEM,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema()}},
        messages=[{"role": "user", "content": f"<article>\n{article}\n</article>\n\nAnnotate this animal."}],
    )


def parse_message(msg):
    if msg.stop_reason != "end_turn":
        raise ValueError(f"stop_reason={msg.stop_reason}")
    return to_attributes(json.loads(next(b.text for b in msg.content if b.type == "text")))


def write_outputs(which, results):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{which}_evidence.jsonl", "w") as f:
        for name in sorted(results):
            f.write(json.dumps({"animal_name": name, **results[name]}) + "\n")
    cols = ZOO_BOOL[:12] + ["legs"] + ZOO_BOOL[12:] + VISUAL
    with open(OUT / f"{which}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["animal_name"] + cols + ["n_from_article"])
        for name in sorted(results):
            a = results[name]
            vals = [int(a[c]["value"]) if c != "legs" else a[c]["value"] for c in cols]
            w.writerow([name] + vals + [sum(a[c]["source"] == "article" for c in cols)])
    print(f"{len(results)} animals -> {OUT / f'{which}.csv'}")


def pilot(which, n):
    import anthropic
    client = anthropic.Anthropic()
    for name, _ in animals(which)[:n]:
        msg = client.messages.create(**params(name))
        a = parse_message(msg)
        pos = [k for k, v in a.items() if k != "legs" and v["value"]]
        print(f"\n== {name}  (in {msg.usage.input_tokens} / out {msg.usage.output_tokens} tokens)")
        print(f"  legs={a['legs']['value']}  true: {', '.join(pos)}")
        print(f"  from article: {sum(v['source'] == 'article' for v in a.values())}/{len(a)}")


def submit(which):
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    state = OUT / f"{which}_batch.json"
    if state.exists():
        sys.exit(f"{state} exists: a batch was already submitted (run collect, or delete it to resubmit)")
    names = [n for n, _ in animals(which) if wiki_path(n).exists()]
    client = anthropic.Anthropic()
    batch = client.messages.batches.create(requests=[
        Request(custom_id=n, params=MessageCreateParamsNonStreaming(**params(n))) for n in names])
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"batch_id": batch.id, "n": len(names), "created": time.strftime("%F %T")}, open(state, "w"))
    print(f"batch {batch.id}: {len(names)} requests")


def collect(which):
    import anthropic
    client = anthropic.Anthropic()
    batch_id = json.load(open(OUT / f"{which}_batch.json"))["batch_id"]
    while True:
        b = client.messages.batches.retrieve(batch_id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print(f"processing: {c.processing} left, {c.succeeded} done", flush=True)
        time.sleep(60)
    results, failed = {}, []
    for r in client.messages.batches.results(batch_id):
        if r.result.type != "succeeded":
            failed.append(f"{r.custom_id} ({r.result.type})")
            continue
        try:
            results[r.custom_id] = parse_message(r.result.message)
        except (ValueError, StopIteration) as e:
            failed.append(f"{r.custom_id} ({e})")
    write_outputs(which, results)
    if failed:
        print("failed:", ", ".join(failed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "pilot", "submit", "collect"])
    ap.add_argument("--set", dest="which", choices=["zoo", "new"], required=True)
    ap.add_argument("--n", type=int, default=3, help="pilot: number of animals")
    args = ap.parse_args()
    {"fetch": lambda: fetch(args.which), "pilot": lambda: pilot(args.which, args.n),
     "submit": lambda: submit(args.which), "collect": lambda: collect(args.which)}[args.step]()


if __name__ == "__main__":
    main()
