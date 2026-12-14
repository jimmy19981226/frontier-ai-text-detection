"""Add one extra AI generator to the training and validation sets (experiment 2).

Writes data/cleaned/train_plus_<generator>.jsonl and val_plus_<generator>.jsonl:
the original train/val rows unchanged, plus that generator's passages on the same
train/val titles, marked as a seen generator.

  python -m src.data.build_extra_train gpt-oss   # weak-model control (run C)
  python -m src.data.build_extra_train kimi      # frontier generator (run B)
  python -m src.data.build_extra_train kimi --only   # human + Kimi only (run D)

With --only, the four original generators are dropped and the files are named
{train,val}_only_<generator>.jsonl.
"""
import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data/cleaned"
SOURCES = {"gpt-oss": CLEANED / "reserved_gpt_oss.jsonl",
           "kimi": ROOT / "data/generated/frontier/kimi/texts.jsonl"}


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

    extra = [as_cleaned_row(r, args.generator) for r in read(SOURCES[args.generator])]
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
            if h is None or r["label"] != 1 or r["generator"] != args.generator:
                raise ValueError(f"{r['id']}: not an AI passage on a {split} title")
            if (r["title"], r["source"]) != (h["title"], h["source"]):
                raise ValueError(f"{r['id']}: title or source differs from the human row")
            added.append(dict(r, generator_role="seen"))
        if len({r["human_id"] for r in added}) != len(added):
            raise ValueError(f"duplicate {args.generator} titles in {split}")
        out = CLEANED / f"{split}_{'only' if args.only else 'plus'}_{args.generator}.jsonl"
        with out.open("w") as fh:
            for r in base + added:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = collections.Counter(r.get("generator") or "human" for r in base + added)
        print(f"{out.relative_to(ROOT)}: {len(base):,} + {len(added):,} = {len(base) + len(added):,} | {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
