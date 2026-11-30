#!/usr/bin/env python
"""Step 4 (done early): lock the train / val / test split by title.

Splits each source separately (80/10/10 by default). arXiv is also split
within each subject group, so every split has the same subject mix.
Every AI text generated later inherits the split of its title.

Output: data/processed/human_split.jsonl  (all human texts + a "split" field)
        data/processed/split_stats.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def apportion(total, sizes):
    """Split `total` across groups in proportion to their sizes (largest remainder), summing exactly."""
    n = sum(sizes.values())
    raw = {g: total * k / n for g, k in sizes.items()}
    out = {g: int(v) for g, v in raw.items()}
    for g in sorted(raw, key=lambda g: raw[g] - out[g], reverse=True)[: total - sum(out.values())]:
        out[g] += 1
    return out


def assign(items, rng, n_val, n_test):
    items = items[:]
    rng.shuffle(items)
    for i, rec in enumerate(items):
        rec["split"] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arxiv", default="data/human/arxiv.jsonl")
    ap.add_argument("--wikipedia", default="data/human/wikipedia.jsonl")
    ap.add_argument("--out", default="data/processed/human_split.jsonl")
    ap.add_argument("--val", type=float, default=0.10)
    ap.add_argument("--test", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    arxiv, wiki = load(args.arxiv), load(args.wikipedia)

    titles = [r["title"].lower() for r in arxiv + wiki]
    dupes = [t for t, c in Counter(titles).items() if c > 1]
    if dupes:
        raise SystemExit(f"{len(dupes)} duplicate titles found, e.g. {dupes[:3]}")

    by_group = defaultdict(list)
    for r in arxiv:
        by_group[r["group"]].append(r)
    sizes = {g: len(v) for g, v in sorted(by_group.items())}
    val_per = apportion(round(len(arxiv) * args.val), sizes)
    test_per = apportion(round(len(arxiv) * args.test), sizes)
    records = []
    for g in sizes:
        records += assign(by_group[g], rng, val_per[g], test_per[g])
    records += assign(wiki, rng, round(len(wiki) * args.val), round(len(wiki) * args.test))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts = Counter((r["source"], r["split"]) for r in records)
    table = {src: {s: counts[(src, s)] for s in ["train", "val", "test"]}
             for src in ["arxiv", "wikipedia"]}
    table["total"] = {s: sum(table[src][s] for src in ["arxiv", "wikipedia"])
                      for s in ["train", "val", "test"]}
    groups = {g: {s: sum(1 for r in by_group[g] if r["split"] == s)
                  for s in ["train", "val", "test"]} for g in sorted(by_group)}
    stats = {"created": datetime.now().strftime("%Y-%m-%d %H:%M"),
             "settings": vars(args), "counts": table, "arxiv_groups": groups}
    out.with_name("split_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"{'':10s}{'train':>8s}{'val':>8s}{'test':>8s}")
    for k, v in table.items():
        print(f"{k:10s}{v['train']:8d}{v['val']:8d}{v['test']:8d}")
    print(f"\nSaved {len(records)} texts with a split label to {out}")


if __name__ == "__main__":
    main()
