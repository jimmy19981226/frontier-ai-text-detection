#!/usr/bin/env python
"""Step 1b: select human-written Wikipedia introductions from the May 1, 2020 dump.

Keeps only the intro (text before the first section heading), cleans leftover
markup, filters out lists / disambiguation pages / stubs / messy intros, and
takes a uniform random sample with a fixed seed.

Output: data/human/wikipedia.jsonl  (one article per line)
        data/human/wikipedia_stats.json  (counts for the report)
"""
import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from datasets import Dataset
from tqdm import tqdm

SKIP_TITLE = re.compile(
    r"^(List of|Lists of|Index of|Outline of|Timeline of|Glossary of|Bibliography of)\b"
    r"|\(disambiguation\)", re.IGNORECASE)
DISAMBIG = re.compile(r"\b(may refer to|may also refer to|can refer to|refers to:)", re.IGNORECASE)
SENTENCE_END = (".", "!", "?", '"', "'", ")", ":", ";")
# Wiki markup that survived the dump's conversion to plain text: <ref> tags, templates, links
LEFTOVER_MARKUP = re.compile(r"</?ref\b|<[a-zA-Z/][^>]*>|\{\{|\}\}|\[\[|\]\]|\|")
# A finished intro ends with . ! or ?, optionally followed by closing quotes or brackets
FINISHED = re.compile(r"[.!?][\"'”’)\]]*$")


def is_heading(block):
    """A section heading is a short single line that doesn't end like a sentence."""
    b = block.strip()
    return ("\n" not in b and len(b.split()) <= 10 and not b.endswith(SENTENCE_END))


def clean(text):
    text = re.sub(r"\(\s*(?:[;,]\s*)+", "(", text)   # "(; , born 1990)" -> "(born 1990)"
    text = re.sub(r"(?:\s*[;,])+\s*\)", ")", text)   # "(born 1990; )" -> "(born 1990)"
    text = re.sub(r"\(\s*\)", "", text)               # empty brackets left by removed markup
    text = re.sub(r"[ \t]+", " ", text)                # repeated spaces
    text = re.sub(r" +([,.;:!?])", r"\1", text)        # space before punctuation
    return text.strip()


def extract_intro(text):
    """Return the paragraphs before the first heading, or None if the intro looks broken."""
    paragraphs = []
    for block in text.split("\n\n"):
        b = block.strip()
        if not b:
            continue
        if is_heading(b) or b.startswith("Category:"):
            break
        if "\n" in b:                      # lists, tables, infobox leftovers
            return None
        paragraphs.append(clean(b))
    if not paragraphs:
        return None
    if any(not p[0].isalnum() and p[0] not in "\"'(" for p in paragraphs):
        return None                        # starts with "," etc. -> removed template
    return " ".join(paragraphs)


def mostly_english(text):
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / max(len(text), 1) < 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/wikipedia/wikipedia-train.arrow")
    ap.add_argument("--out", default="data/human/wikipedia.jsonl")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--max-words", type=int, default=300)
    ap.add_argument("--exclude-titles", default="data/human/arxiv.jsonl",
                    help="jsonl file whose titles must not be reused (keeps every title unique)")
    args = ap.parse_args()

    ds = Dataset.from_file(args.input)
    total = len(ds)

    taken_titles = set()
    if args.exclude_titles and Path(args.exclude_titles).exists():
        with open(args.exclude_titles) as f:
            taken_titles = {json.loads(line)["title"].lower() for line in f}

    # Visit articles in a fixed random order and keep the first n that pass every filter.
    # This gives a uniform random sample of eligible intros without reading all 6M articles.
    order = np.random.default_rng(args.seed).permutation(total)
    dropped = Counter()
    selected = []
    examined = 0
    bar = tqdm(total=args.n, desc="selected")
    for idx in order:
        if len(selected) >= args.n:
            break
        examined += 1
        art = ds[int(idx)]
        title = art["title"].strip()
        if SKIP_TITLE.search(title):
            dropped["list_or_disambiguation_title"] += 1; continue
        intro = extract_intro(art["text"])
        if intro is None:
            dropped["no_clean_intro"] += 1; continue
        if DISAMBIG.search(intro):
            dropped["disambiguation_page"] += 1; continue
        if LEFTOVER_MARKUP.search(intro):
            dropped["leftover_markup"] += 1; continue
        if not FINISHED.search(intro):
            dropped["unfinished_intro"] += 1; continue
        n_words = len(intro.split())
        if not (args.min_words <= n_words <= args.max_words):
            dropped["length"] += 1; continue
        if not mostly_english(intro):
            dropped["non_english"] += 1; continue
        if title.lower() in taken_titles:
            dropped["duplicate_title"] += 1; continue
        taken_titles.add(title.lower())
        selected.append({
            "id": f"wiki-{int(idx)}",
            "row_index": int(idx),
            "source": "wikipedia",
            "title": title,
            "text": intro,
            "n_words": n_words,
        })
        bar.update(1)
    bar.close()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for rec in selected:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    lengths = [r["n_words"] for r in selected]
    pass_rate = len(selected) / max(examined, 1)
    stats = {
        "source": "English Wikipedia dump 2020-05-01 (Hugging Face wikipedia 20200501.en, "
                  "via SamuelYang/wikipedia_20200501.en)",
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "settings": vars(args),
        "articles_in_dump": total,
        "articles_examined": examined,
        "dropped": dict(dropped),
        "pass_rate": round(pass_rate, 4),
        "estimated_eligible_in_dump": int(pass_rate * total),
        "selected_total": len(selected),
        "words": {"min": min(lengths), "max": max(lengths),
                  "mean": round(sum(lengths) / len(lengths), 1)} if lengths else {},
    }
    stats_path = out.with_name(out.stem + "_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2))

    print(json.dumps({k: stats[k] for k in
                      ["articles_in_dump", "articles_examined", "dropped", "pass_rate",
                       "estimated_eligible_in_dump", "selected_total", "words"]}, indent=2))
    for rec in selected[:3]:
        print(f"\n[{rec['title']}] ({rec['n_words']} words)\n{rec['text'][:300]}...")
    print(f"\nSaved {len(selected)} intros to {out} and stats to {stats_path}")


if __name__ == "__main__":
    main()
