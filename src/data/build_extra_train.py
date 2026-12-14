"""Add one extra AI generator to the training and validation sets (experiment 2).

Writes data/cleaned/train_plus_<generator>.jsonl and val_plus_<generator>.jsonl:
the original train/val rows unchanged, plus that generator's passages on the same
train/val titles, marked as a seen generator.

  python -m src.data.build_extra_train gpt-oss   # weak-model control (run C)
  python -m src.data.build_extra_train kimi      # frontier generator (run B)
  python -m src.data.build_extra_train kimi --only   # human + Kimi only (run D)
  python -m src.data.build_extra_train kimi4 --only  # human + 4 Kimi samples per title

kimi4 uses the four Kimi samples per title (texts.jsonl and texts_s2..s4.jsonl), labeled
as generators kimi, kimi-s2, kimi-s3, kimi-s4, matching the baseline's four AI passages
per title.

With --only, the four original generators are dropped and the files are named
{train,val}_only_<generator>.jsonl.
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data/cleaned"
KIMI = ROOT / "data/generated/frontier/kimi"
# name -> [(file, generator label)]
SOURCES = {"gpt-oss": [(CLEANED / "reserved_gpt_oss.jsonl", "gpt-oss")],
           "kimi": [(KIMI / "texts.jsonl", "kimi")],
           "kimi4": [(KIMI / "texts.jsonl", "kimi")] + [(KIMI / f"texts_s{k}.jsonl", f"kimi-s{k}") for k in (2, 3, 4)]}


def as_cleaned_row(r, generator):
    """Raw generation record -> the cleaned row format used by train.jsonl."""
    if "label" in r:
        return r
    text = r["text"].strip()
    return {"id": f"{r['human_id']}--{generator}", "title": r["title"], "source": r["source"],
            "split": r["split"], "human_id": r["human_id"], "text": text,
            "n_words": len(text.split()), "label": 1, "generator": generator, "generator_role": "seen"}


def read(path):
    return [json.loads(line) for line in path.open() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generator", choices=sorted(SOURCES))
    ap.add_argument("--only", action="store_true", help="Keep only human rows plus this generator")
    args = ap.parse_args()

    extra = [as_cleaned_row(r, gen) for path, gen in SOURCES[args.generator] for r in read(path)]
    generators = {gen for _, gen in SOURCES[args.generator]}
    for split in ("train", "val"):
        base = read(CLEANED / f"{split}.jsonl")
        if args.only:
            base = [r for r in base if r["label"] == 0]
        humans = {r["human_id"]: r for r in base if r["label"] == 0}
        added = []
        for r in extra:
            if r["split"] != split:
                continue
            h = humans.get(r["human_id"])
            if h is None or r["label"] != 1 or r["generator"] not in generators:
                raise ValueError(f"{r['id']}: not an AI passage on a {split} title")
            if (r["title"], r["source"]) != (h["title"], h["source"]):
                raise ValueError(f"{r['id']}: title or source differs from the human row")
            added.append(dict(r, generator_role="seen"))
        if len({(r["human_id"], r["generator"]) for r in added}) != len(added):
            raise ValueError(f"duplicate {args.generator} titles in {split}")
        out = CLEANED / f"{split}_{'only' if args.only else 'plus'}_{args.generator}.jsonl"
        with out.open("w") as fh:
            for r in base + added:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = collections.Counter(r.get("generator") or "human" for r in base + added)
        print(f"{out.relative_to(ROOT)}: {len(base):,} + {len(added):,} = {len(base) + len(added):,} | {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
