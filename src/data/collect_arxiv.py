#!/usr/bin/env python
"""Step 1: select human-written arXiv abstracts from before 2020.

Filters each paper (date, last update, withdrawn, length, language, duplicate
title), assigns it to one of the 8 arXiv subject groups by its first category,
then randomly picks an equal number per group with a fixed seed.

Output: data/human/arxiv.jsonl  (one paper per line)
        data/human/arxiv_stats.json  (counts for the report)
"""
import argparse
import glob
import json
import random
import re
from collections import Counter
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import pyarrow.parquet as pq
from tqdm import tqdm

GROUPS = ["cs", "math", "physics", "stat", "q-bio", "q-fin", "eess", "econ"]
PHYSICS_ARCHIVES = {
    "astro-ph", "cond-mat", "gr-qc", "hep-ex", "hep-lat", "hep-ph", "hep-th",
    "math-ph", "nlin", "nucl-ex", "nucl-th", "physics", "quant-ph",
}
# Old archive names that arXiv later merged into a group
OLD_ARCHIVES = {
    "chao-dyn": "physics", "solv-int": "physics", "patt-sol": "physics",
    "adap-org": "physics", "comp-gas": "physics", "acc-phys": "physics",
    "ao-sci": "physics", "atom-ph": "physics", "bayes-an": "physics",
    "chem-ph": "physics", "plasm-ph": "physics", "supr-con": "physics",
    "mtrl-th": "physics", "dg-ga": "math", "alg-geom": "math",
    "funct-an": "math", "q-alg": "math", "cmp-lg": "cs",
}
WITHDRAWN = re.compile(r"\b(withdrawn|has been removed|retracted)\b", re.IGNORECASE)
COLUMNS = ["id", "title", "abstract", "categories", "versions", "update_date", "comments"]


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def group_of(categories):
    if not categories:
        return None
    first = categories.split()[0]
    archive = first.split(".")[0]
    if archive in PHYSICS_ARCHIVES:
        return "physics"
    if archive in OLD_ARCHIVES:
        return OLD_ARCHIVES[archive]
    return archive if archive in GROUPS else None


def first_version_date(versions):
    if not versions:
        return None
    v1 = next((v for v in versions if v.get("version") == "v1"), versions[0])
    try:
        return parsedate_to_datetime(v1["created"]).replace(tzinfo=None)
    except (TypeError, ValueError, KeyError):
        return None


def mostly_english(text):
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / max(len(text), 1) < 0.05


def allocate(n, available):
    """Split n equally across groups; groups short on papers give their spots to others."""
    target = {g: 0 for g in available}
    remaining, open_groups = n, [g for g in available if available[g] > 0]
    while remaining > 0 and open_groups:
        share, extra = divmod(remaining, len(open_groups))
        for i, g in enumerate(open_groups):
            want = share + (1 if i < extra else 0)
            take = min(want, available[g] - target[g])
            target[g] += take
            remaining -= take
        open_groups = [g for g in open_groups if target[g] < available[g]]
    return target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-glob", default="data/raw/arxiv/data/*.parquet")
    ap.add_argument("--out", default="data/human/arxiv.jsonl")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--max-words", type=int, default=300)
    ap.add_argument("--cutoff", default="2020-01-01")
    ap.add_argument("--no-update-filter", action="store_true",
                    help="keep papers whose metadata was updated after the cutoff")
    args = ap.parse_args()

    cutoff = datetime.fromisoformat(args.cutoff)
    rng = random.Random(args.seed)
    files = sorted(glob.glob(args.input_glob))
    if not files:
        raise SystemExit(f"No parquet files match {args.input_glob}")

    dropped = Counter()
    eligible = Counter()
    reservoir = {g: [] for g in GROUPS}   # uniform random sample per group
    seen_titles = set()
    scanned = 0

    for path in tqdm(files, desc="files"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=50_000, columns=COLUMNS):
            for row in batch.to_pylist():
                scanned += 1
                v1 = first_version_date(row["versions"])
                if v1 is None:
                    dropped["no_date"] += 1; continue
                if v1 >= cutoff:
                    dropped["posted_after_cutoff"] += 1; continue
                upd = row["update_date"]
                if not args.no_update_filter and upd is not None and upd >= cutoff:
                    dropped["updated_after_cutoff"] += 1; continue
                abstract, title = clean(row["abstract"]), clean(row["title"])
                if WITHDRAWN.search(abstract) or WITHDRAWN.search(row["comments"] or ""):
                    dropped["withdrawn"] += 1; continue
                n_words = len(abstract.split())
                if not (args.min_words <= n_words <= args.max_words):
                    dropped["length"] += 1; continue
                if not (3 <= len(title.split()) <= 40):
                    dropped["bad_title"] += 1; continue
                if not mostly_english(abstract):
                    dropped["non_english"] += 1; continue
                group = group_of(row["categories"])
                if group is None:
                    dropped["unknown_group"] += 1; continue
                key = title.lower()
                if key in seen_titles:
                    dropped["duplicate_title"] += 1; continue
                seen_titles.add(key)

                eligible[group] += 1
                record = {
                    "id": f"arxiv-{row['id']}",
                    "arxiv_id": row["id"],
                    "source": "arxiv",
                    "title": title,
                    "text": abstract,
                    "category": row["categories"].split()[0],
                    "group": group,
                    "v1_date": v1.strftime("%Y-%m-%d"),
                    "n_words": n_words,
                }
                res, k = reservoir[group], eligible[group]
                if len(res) < args.n:
                    res.append(record)
                else:
                    j = rng.randrange(k)
                    if j < args.n:
                        res[j] = record

    available = {g: len(reservoir[g]) for g in GROUPS}
    target = allocate(args.n, available)
    selected = []
    for g in GROUPS:
        selected.extend(rng.sample(reservoir[g], target[g]))
    rng.shuffle(selected)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lengths = [r["n_words"] for r in selected]
    stats = {
        "source": "librarian-bots/arxiv-metadata-snapshot (mirror of Cornell arXiv metadata on Kaggle)",
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "settings": vars(args),
        "papers_scanned": scanned,
        "dropped": dict(dropped),
        "eligible_per_group": dict(eligible),
        "eligible_total": sum(eligible.values()),
        "selected_per_group": target,
        "selected_total": len(selected),
        "words": {"min": min(lengths), "max": max(lengths),
                  "mean": round(sum(lengths) / len(lengths), 1)} if lengths else {},
    }
    stats_path = out.with_name(out.stem + "_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2))

    print(json.dumps({k: stats[k] for k in
                      ["papers_scanned", "dropped", "eligible_per_group",
                       "selected_per_group", "selected_total", "words"]}, indent=2))
    for rec in selected[:2]:
        print(f"\n[{rec['group']} | {rec['category']} | {rec['v1_date']}] {rec['title']}\n{rec['text'][:300]}...")
    print(f"\nSaved {len(selected)} papers to {out} and stats to {stats_path}")


if __name__ == "__main__":
    main()
