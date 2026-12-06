"""Build an unseen-generator test file and its exact length-matched subset.

The human rows come from the official unseen test (data/cleaned/test_unseen.jsonl).
Each gpt-oss row is replaced by the new generator's passage for the same
human_id, keeping the file order. Generated text is kept as returned, the same
way the gpt-oss rows were kept. If a human_id has no generated passage, its
human row is dropped too, so every human passage stays paired with an AI one.

Length matching groups passages by (domain, exact word count) and, in each
group, randomly samples min(#human, #AI) passages from each class without
replacement (seed 42). Rows are kept in file order. Running this on the gpt-oss
test file reproduces data/cleaned/test_unseen_gpt_oss_length_matched.jsonl.

Usage:
  python -m src.data.build_unseen_test --generator claude \
      --generated data/generated/frontier/claude/texts.jsonl
  python -m src.data.build_unseen_test --match-only data/cleaned/test_unseen.jsonl \
      --out data/cleaned/test_unseen_gpt_oss_length_matched.jsonl
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

BASE = Path("data/cleaned/test_unseen.jsonl")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def write_jsonl(path, rows):
    with Path(path).open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def length_match(rows, seed=42):
    rng = random.Random(seed)
    groups = defaultdict(lambda: ([], []))
    for row in rows:
        groups[(row["source"], row["n_words"])][row["label"]].append(row)
    keep = set()
    for key in sorted(groups):
        human, ai = groups[key]
        n = min(len(human), len(ai))
        if n:
            keep.update(r["id"] for r in rng.sample(human, n))
            keep.update(r["id"] for r in rng.sample(ai, n))
    return [r for r in rows if r["id"] in keep]


def build(base_rows, generated, generator):
    by_id = {}
    for g in generated:
        text = g.get("text", "").strip()
        if text and g["human_id"] not in by_id:
            by_id[g["human_id"]] = g
    rows, missing = [], []
    humans = [r for r in base_rows if r["label"] == 0]
    for r in humans:
        if r["human_id"] not in by_id:
            missing.append(r["human_id"])
    missing_set = set(missing)
    for r in base_rows:
        if r["human_id"] in missing_set:
            continue
        if r["label"] == 0:
            rows.append(r)
            continue
        g = by_id[r["human_id"]]
        for key in ("title", "source", "split"):
            if g[key] != r[key]:
                raise ValueError(f"{r['human_id']}: {key} differs from the human row")
        text = g["text"].strip()
        rows.append({
            "id": f"{r['human_id']}--{generator}", "title": r["title"], "source": r["source"],
            "split": r["split"], "human_id": r["human_id"], "text": text,
            "n_words": len(text.split()), "label": 1, "generator": generator,
            "generator_role": "unseen",
        })
    return rows, missing


def summary(name, rows):
    counts = defaultdict(int)
    for r in rows:
        counts[(r["source"], r["label"])] += 1
    parts = [f"{s} {counts[(s, 0)]} human / {counts[(s, 1)]} AI" for s in ("arxiv", "wikipedia")]
    print(f"{name}: {len(rows)} rows | " + " | ".join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", help="Generator name, e.g. claude")
    ap.add_argument("--generated", type=Path, help="Raw generator texts.jsonl")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--match-only", type=Path, help="Only length-match this existing test file")
    ap.add_argument("--out", type=Path, help="Output path (defaults depend on the mode)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.match_only:
        matched = length_match(read_jsonl(args.match_only), args.seed)
        out = args.out or args.match_only.with_name(args.match_only.stem + "_length_matched.jsonl")
        write_jsonl(out, matched)
        summary(str(out), matched)
        return
    if not (args.generator and args.generated):
        ap.error("--generator and --generated are required unless --match-only is used")

    rows, missing = build(read_jsonl(args.base), read_jsonl(args.generated), args.generator)
    out = args.out or args.base.with_name(f"test_unseen_{args.generator}.jsonl")
    write_jsonl(out, rows)
    summary(str(out), rows)
    print(f"missing generated passages (human row dropped too): {missing or 'none'}")
    matched = length_match(rows, args.seed)
    matched_out = out.with_name(out.stem + "_length_matched.jsonl")
    write_jsonl(matched_out, matched)
    summary(str(matched_out), matched)


if __name__ == "__main__":
    main()
