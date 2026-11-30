#!/usr/bin/env python
"""Extract short Wikipedia subject hints from existing human introductions.

No model, network, or GPU is used. Definitions are excerpts, not generated
summaries. Review flagged hints and a sample of unflagged hints before scaling.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


def first_sentence(text):
    # Avoid ending a sentence at common abbreviations or initials.
    protected = re.sub(
        r"\b(?:St|Mt|Dr|Mr|Mrs|Ms|Jr|Sr|Prof|Rev|No|Inc|Ltd|Co|vs|etc)\.|\b[A-Z]\.",
        lambda m: m[0].replace(".", "\ue000"), text,
    )
    return re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“])', protected, maxsplit=1)[0].replace("\ue000", ".")


def extract_subject(text, max_words=24):
    # Birth dates, pronunciations, and alternate names obscure the definition.
    lead = re.sub(r"\s+", " ", text).strip()
    while re.search(r"\([^()]*\)", lead):
        lead = re.sub(r"\([^()]*\)", "", lead)
    lead = re.sub(r"\s+", " ", lead).strip()
    sentence = first_sentence(lead)
    definition = re.search(r"\b(?:is|was|are|were)\s+", sentence)
    flags = []
    if definition:
        subject = sentence[definition.end():]
        method = "definition_clause"
        # Identity normally precedes biographical details and relative clauses.
        shorter = re.split(r",?\s+(?:who|which|that|where)\b", subject, maxsplit=1)[0]
        if len(shorter.split()) >= 6:
            subject = shorter
    else:
        subject = sentence
        method = "lead_excerpt"
        flags.append("no_definition_clause")
    words = subject.split()
    shortened = len(words) > max_words
    subject = " ".join(words[:max_words]).strip(" ,;:.-")
    # Do not finish a shortened hint on a dangling connector.
    while subject and subject.split()[-1].lower() in {
        "a", "an", "the", "and", "or", "of", "in", "to", "for", "with", "by", "from", "at", "as",
    }:
        subject = subject.rsplit(" ", 1)[0] if " " in subject else ""
    if len(subject.split()) < 3:
        flags.append("short_definition")
    if not subject:
        raise ValueError("Could not extract a subject from the human introduction")
    return subject + ".", method, flags, shortened


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=Path("data/processed/human_split.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/wikipedia_subjects.jsonl"))
    ap.add_argument("--max-words", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing hint file, including manual edits")
    args = ap.parse_args()
    if args.max_words < 3:
        ap.error("--max-words must be at least 3")
    if args.input.resolve() == args.out.resolve():
        ap.error("input and output must be different files")
    if args.out.exists() and not args.overwrite:
        ap.error("hint file exists; review it or explicitly use --overwrite to replace it")
    hints, seen = [], set()
    with args.input.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["source"] != "wikipedia":
                continue
            if rec["id"] in seen:
                raise ValueError(f"Duplicate ID: {rec['id']}")
            seen.add(rec["id"])
            subject, method, flags, shortened = extract_subject(rec["text"], args.max_words)
            hints.append({
                "id": rec["id"], "title": rec["title"], "subject": subject,
                "method": method, "review_flags": flags, "shortened": shortened,
                "reviewed": False,
                "source_text_sha256": hashlib.sha256(rec["text"].encode("utf-8")).hexdigest(),
            })
    if not hints:
        raise ValueError("No Wikipedia records found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w" if args.overwrite else "x", encoding="utf-8") as f:
        for hint in hints:
            f.write(json.dumps(hint, ensure_ascii=False) + "\n")
    flags = Counter(flag for hint in hints for flag in hint["review_flags"])
    print(f"Saved {len(hints):,} Wikipedia hints to {args.out}")
    print(f"Hints needing review: {sum(bool(h['review_flags']) for h in hints):,}")
    print(f"Review flags: {dict(flags)}")
    print("Review excerpts for clarity; automatic extraction does not establish semantic correctness.")


if __name__ == "__main__":
    main()
