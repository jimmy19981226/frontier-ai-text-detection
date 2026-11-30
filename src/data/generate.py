#!/usr/bin/env python
"""Generate AI counterparts of human_split.jsonl, one model per invocation.

Preview without model dependencies:
    python src/data/generate.py --model phi --limit 20 --dry-run
Pilot on an allocated GPU, then omit --limit for the full run:
    python src/data/generate.py --model phi --limit 20

Completed IDs are skipped on restart. Run only one writer per output file.
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import textwrap
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


MODELS = {
    "llama": "meta-llama/Llama-3.3-70B-Instruct",
    "gemma": "google/gemma-4-31B-it",
    "olmo": "allenai/Olmo-3.1-32B-Instruct",
    "phi": "microsoft/phi-4",
    "gpt-oss": "openai/gpt-oss-120b",
}
PROMPT_VERSION = 1


def duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def panel(title, lines):
    """Plain text panels work in terminals and redirected Slurm logs."""
    width = max(40, min(shutil.get_terminal_size(fallback=(88, 24)).columns, 100))
    print("\n" + "=" * width, flush=True)
    print(title, flush=True)
    print("-" * width, flush=True)
    for line in lines:
        print(textwrap.fill(str(line), width=width, subsequent_indent="  "), flush=True)
    print("=" * width, flush=True)


@contextmanager
def activity(label):
    """Show elapsed time during blocking model calls, without extra packages."""
    started = time.perf_counter()
    stopped = threading.Event()
    interactive = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    print(f"{label}...", flush=True)

    def update():
        frames = "|/-\\"
        tick = 0
        while not stopped.wait(0.2 if interactive else 30):
            elapsed = duration(time.perf_counter() - started)
            if interactive:
                print(f"\r  {frames[tick % len(frames)]} Working | elapsed {elapsed}", end="", flush=True)
            else:
                print(f"  Still working: {label} | elapsed {elapsed}", flush=True)
            tick += 1

    worker = threading.Thread(target=update, daemon=True)
    worker.start()
    finished = False
    try:
        yield
        finished = True
    finally:
        stopped.set()
        worker.join()
        if interactive:
            print("\r" + " " * 55 + "\r", end="", flush=True)
        state = "Finished" if finished else "Stopped before completion"
        print(f"{state}: {label} | {duration(time.perf_counter() - started)}", flush=True)


def show_result(result, completed, total, session_count, session_total, elapsed, total_tokens, preview_chars):
    fraction = completed / total
    filled = int(fraction * 24)
    bar = "#" * filled + "-" * (24 - filled)
    eta = elapsed / session_count * (session_total - session_count)
    status = "REVIEW: " + ", ".join(result["quality_flags"]) if result["quality_flags"] else "OK"
    lines = [
        f"Progress [{bar}] {fraction:.1%} | {completed:,}/{total:,} selected titles saved",
        f"This run: {session_count:,}/{session_total:,} | elapsed {duration(elapsed)} | ETA {duration(eta)}",
        f"Output: {result['n_words']} words | {result['n_generated_tokens']} tokens | "
        f"average {total_tokens / max(elapsed, 0.001):.1f} generated tokens/s",
        f"Quality: {status}",
    ]
    panel("SAVED " + result["human_id"], lines)
    if preview_chars != 0:
        text = result["text"]
        if preview_chars > 0 and len(text) > preview_chars:
            text = text[:preview_chars].rstrip() + " ... [preview shortened]"
        print("Generated text:" if preview_chars == -1 else "Generated text preview:", flush=True)
        width = max(40, min(shutil.get_terminal_size(fallback=(88, 24)).columns, 100))
        for paragraph in (text or "[No final answer extracted; review raw_text in the output file.]").splitlines():
            print(textwrap.fill(paragraph, width=width), flush=True)


def make_prompt(record, min_words, max_words):
    if record["source"] == "arxiv":
        task = f'Write an arXiv-style research paper abstract for a paper titled {json.dumps(record["title"], ensure_ascii=False)}. '
    else:
        task = (
            "Write the introduction of an English Wikipedia article.\n"
            f'Title: {json.dumps(record["title"], ensure_ascii=False)}\n'
            f'Subject: {record["subject"]}\n'
            "Describe this specific subject. Use the subject hint only as context, "
            "and write the introduction in your own words.\n"
        )
    return (
        task +
        f"Write {min_words}–{max_words} words in English. "
        "Return only the finished prose, without a title, heading, markdown, "
        "conversational preamble, or explanation of your writing process."
    )


def load_records(path):
    records, ids, titles = [], set(), set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            for key in ("id", "title", "source", "split"):
                if not isinstance(rec.get(key), str) or not rec[key].strip():
                    raise ValueError(f"{path}:{line_no}: missing or invalid {key}")
            if rec["source"] not in ("arxiv", "wikipedia"):
                raise ValueError(f"{path}:{line_no}: unknown source")
            if rec["split"] not in ("train", "val", "test"):
                raise ValueError(f"{path}:{line_no}: unknown split")
            title = rec["title"].strip().casefold()
            if rec["id"] in ids or title in titles:
                raise ValueError(f"{path}:{line_no}: duplicate ID or title")
            ids.add(rec["id"])
            titles.add(title)
            records.append(rec)
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def attach_subjects(path, selected):
    """Attach source-verified Wikipedia hints and fingerprint the frozen manifest."""
    wiki = [r for r in selected if r["source"] == "wikipedia"]
    if not wiki:
        return None
    if not path.is_file():
        raise ValueError(f"Missing {path}. First run: python src/data/prepare_subject_hints.py")
    contents = path.read_bytes()
    hints = {}
    for line_no, line in enumerate(contents.splitlines(), 1):
        if not line.strip():
            continue
        hint = json.loads(line)
        if not isinstance(hint.get("id"), str) or not hint["id"]:
            raise ValueError(f"{path}:{line_no}: missing ID")
        if hint["id"] in hints:
            raise ValueError(f"{path}:{line_no}: duplicate hint ID")
        if not isinstance(hint.get("subject"), str) or not hint["subject"].strip():
            raise ValueError(f"{path}:{line_no}: missing subject")
        flags = hint.get("review_flags", [])
        if not isinstance(flags, list) or not all(isinstance(flag, str) for flag in flags):
            raise ValueError(f"{path}:{line_no}: invalid review_flags")
        if not isinstance(hint.get("reviewed", False), bool):
            raise ValueError(f"{path}:{line_no}: invalid reviewed field")
        hints[hint["id"]] = hint
    for rec in wiki:
        hint = hints.get(rec["id"])
        if hint is None:
            raise ValueError(f"{path}: no subject for {rec['id']} ({rec['title']})")
        expected = hashlib.sha256(rec["text"].encode("utf-8")).hexdigest()
        if hint.get("title") != rec["title"] or hint.get("source_text_sha256") != expected:
            raise ValueError(f"{path}: subject source changed for {rec['id']}; review/rebuild hints")
        rec["subject"] = hint["subject"].strip()
        rec["subject_review_flags"] = hint.get("review_flags", [])
        rec["subject_reviewed"] = hint.get("reviewed", False)
    return hashlib.sha256(contents).hexdigest()


def record_seed(seed, record_id):
    """Stable per-title sampling seed, independent of resume position."""
    digest = hashlib.sha256(f"{seed}:{record_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def extract_final(raw, model):
    """Remove reasoning envelopes before removing any special tokens."""
    text = raw
    if model == "gpt-oss":
        # Tokenizer versions decode Harmony headers using either naming scheme.
        markers = list(re.finditer(
            r"<\|(?:meta_sep|channel)\|>final<\|(?:im_sep|message)\|>", text
        ))
        short_header = re.match(r"final<\|(?:im_sep|message)\|>", text)
        if markers:
            text = text[markers[-1].end():]
        elif short_header:
            text = text[short_header.end():]
        else:
            # A token limit may have stopped the model inside its analysis.
            return ""
    if "<|channel>thought" in text:
        if "<channel|>" not in text:
            return ""
        text = text.split("<channel|>", 1)[1]
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:
        return ""
    # Strip turn terminators, leaving the prose itself for the later cleaning step.
    text = re.split(
        r"<\|im_end\|>|<\|im_start\|>|<\|fim_suffix\|>|<\|eot_id\|>"
        r"|<\|endoftext\|>|<\|end\|>|<\|finish\|>|<\|return\|>|<\|start\|>"
        r"|<end_of_turn>|<turn\|>|<\|turn>|<eos>", text, maxsplit=1
    )[0]
    return text.strip()


def completed_records(path, config, records):
    """Verify settings and title assignments before resuming an existing file."""
    done = set()
    if not path.exists():
        return done
    by_id = {r["id"]: r for r in records}
    with path.open("rb") as f:
        for line_no, line in enumerate(f, 1):
            try:
                saved = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                raise ValueError(
                    f"{path}:{line_no}: invalid JSON; inspect the interrupted "
                    "last line before resuming (the script never deletes records)."
                ) from exc
            if saved.get("generation") != config:
                raise ValueError(f"{path}:{line_no}: generation settings differ; use another --out")
            rec_id = saved["human_id"]
            if rec_id in done:
                raise ValueError(f"{path}:{line_no}: duplicate completed ID {rec_id}")
            current = by_id.get(rec_id)
            if current is None or any(saved[k] != current[k] for k in ("title", "source", "split")):
                raise ValueError(f"{path}:{line_no}: input titles or splits changed; use another --out")
            done.add(rec_id)
    return done


def check_revision(path, revision):
    """A moving HF branch must not silently mix different weights on resume."""
    if revision is None or not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            previous = json.loads(line).get("model_revision")
            if previous is not None and previous != revision:
                raise ValueError("Resolved model revision changed; pin --revision or use another --out")


class Generator:
    def __init__(self, args):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
        except ImportError as exc:
            raise RuntimeError(
                "Activate your model environment and install torch, transformers, "
                "and accelerate. --dry-run needs only Python."
            ) from exc
        self.torch, self.set_seed = torch, set_seed
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU available. Run generation inside a GPU allocation.")
        load_args = {"revision": args.revision, "device_map": "auto", "dtype": args.dtype}
        if args.model == "gpt-oss":
            # Leave headroom for dequantization buffers, dispatch hooks and KV
            # cache. The offline BF16 fallback must not pack an 80-GB GPU full.
            load_args["device_map"] = "balanced"
            load_args["max_memory"] = {
                i: int(torch.cuda.get_device_properties(i).total_memory * 0.85)
                for i in range(torch.cuda.device_count())
            }
            budgets = ", ".join(f"GPU {i}: {n / 2**30:.1f} GiB" for i, n in load_args["max_memory"].items())
            print(f"gpt-oss weight placement budgets: {budgets}", flush=True)
        if args.model == "gemma":
            from transformers import AutoModelForMultimodalLM, AutoProcessor
            self.processor = AutoProcessor.from_pretrained(args.model_id, revision=args.revision)
            self.tokenizer = self.processor.tokenizer
            self.model = AutoModelForMultimodalLM.from_pretrained(args.model_id, **load_args)
        else:
            self.processor = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
            self.tokenizer = self.processor
            self.model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_args)
        self.model.eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)
        self.name = args.model

    def generate(self, prompt, seed, config):
        self.set_seed(seed)
        template_args = {}
        if self.name == "gemma":
            template_args["enable_thinking"] = False
        elif self.name == "gpt-oss":
            template_args["reasoning_effort"] = "low"
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", **template_args,
        ).to(self.model.device)
        prompt_length = inputs["input_ids"].shape[-1]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=True,
                temperature=config["temperature"], top_p=config["top_p"],
                top_k=0, repetition_penalty=1.0, num_beams=1,
                max_new_tokens=config["max_new_tokens"], pad_token_id=pad_id,
            )
        tokens = output[0, prompt_length:]
        raw = self.tokenizer.decode(tokens, skip_special_tokens=False)
        return raw, len(tokens)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--model-id", help="Override the Hugging Face ID, e.g. with a local checkpoint")
    ap.add_argument("--revision", default="main", help="HF revision; use a commit hash to pin weights")
    ap.add_argument("--input", type=Path, default=Path("data/processed/human_split.jsonl"))
    ap.add_argument("--out", type=Path, help="Default: data/generated/MODEL/texts.jsonl")
    ap.add_argument("--subject-hints", type=Path, default=Path("data/processed/wikipedia_subjects.jsonl"))
    ap.add_argument("--source", choices=["arxiv", "wikipedia"])
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, help="Select this many shuffled titles BEFORE skipping completed IDs")
    ap.add_argument("--min-words", type=int, default=100)
    ap.add_argument("--max-words", type=int, default=300)
    ap.add_argument("--max-new-tokens", type=int, default=1024,
                    help="Token budget, including any reasoning; separate from the requested word count")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="Preview prompts; do not load a model or write files")
    ap.add_argument("--preview-chars", type=int, default=600,
                    help="Characters of final text to display per record; -1 for all, 0 to hide (default: 600)")
    args = ap.parse_args()
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be positive")
    if args.preview_chars < -1:
        ap.error("--preview-chars must be -1 or nonnegative")
    if not 1 <= args.min_words <= args.max_words or args.max_new_tokens < 1:
        ap.error("require 1 <= min-words <= max-words and a positive max-new-tokens")
    if not 0 < args.temperature or not 0 < args.top_p <= 1:
        ap.error("temperature must be positive and top-p must be in (0, 1]")
    args.model_id = args.model_id or MODELS[args.model]
    args.out = args.out or Path("data/generated") / args.model / "texts.jsonl"
    if args.input.resolve() == args.out.resolve():
        ap.error("input and output must be different files")
    return args


def main():
    args = parse_args()
    records = load_records(args.input)
    selected = [r for r in records if (not args.source or r["source"] == args.source)
                and (not args.split or r["split"] == args.split)]
    random.Random(args.seed).shuffle(selected)
    if args.limit is not None:
        selected = selected[:args.limit]
    # Freeze hints for the full input, so changing --limit or --source cannot
    # silently change prompt settings when extending/resuming a pilot.
    hints_hash = attach_subjects(args.subject_hints, records)
    config = {
        "model": args.model, "model_id": args.model_id, "revision": args.revision,
        "prompt_version": PROMPT_VERSION, "seed": args.seed, "dtype": args.dtype,
        "temperature": args.temperature, "top_p": args.top_p, "top_k": 0,
        "repetition_penalty": 1.0, "max_new_tokens": args.max_new_tokens,
        "min_words": args.min_words, "max_words": args.max_words,
        "reasoning": "low" if args.model == "gpt-oss" else "disabled_or_not_requested",
        "subject_hints_sha256": hints_hash,
    }
    done = completed_records(args.out, config, records)
    pending = [r for r in selected if r["id"] not in done]
    already_saved = len(selected) - len(pending)
    panel("AI TEXT GENERATION" + (" | DRY RUN" if args.dry_run else ""), [
        f"Model: {args.model_id} | revision: {args.revision}",
        f"Input: {args.input}", f"Output: {args.out}",
        f"Selected: {len(selected):,} | already saved: {already_saved:,} | pending: {len(pending):,}",
        f"Sampling: temperature={args.temperature}, top_p={args.top_p}, seed={args.seed}",
        f"Target: {args.min_words}-{args.max_words} words | token budget: {args.max_new_tokens:,}",
        f"Prompt version: {PROMPT_VERSION} | Wikipedia hints: {args.subject_hints if hints_hash else 'not needed'}",
        f"Selected hints needing review: {sum(bool(r.get('subject_review_flags')) for r in selected):,}",
        f"Selected hints reviewed: {sum(r.get('subject_reviewed', False) for r in selected):,} / "
        f"{sum(r['source'] == 'wikipedia' for r in selected):,} Wikipedia titles",
    ])
    if args.model == "gpt-oss":
        print("HELD-OUT GENERATOR: use only test-title outputs for evaluation; never train on these texts.", flush=True)
    if args.dry_run:
        for r in pending[:3]:
            panel(f"PROMPT PREVIEW | {r['id']} | {r['source']} | {r['split']}", [
                make_prompt(r, args.min_words, args.max_words)
            ])
        print("Dry run complete. No model loaded and no files written.", flush=True)
        return
    if not pending:
        print("All selected titles are already saved. Nothing to generate.", flush=True)
        return

    with activity("Loading tokenizer and model"):
        backend = Generator(args)
    check_revision(args.out, backend.revision)
    print(f"Model ready | resolved revision: {backend.revision or 'unavailable'}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    total_tokens, flagged = 0, 0
    # Refuse malformed last lines above; a valid last line may just lack its newline.
    needs_newline = False
    if args.out.exists() and args.out.stat().st_size:
        with args.out.open("rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
    with args.out.open("a", encoding="utf-8") as f:
        if needs_newline:
            f.write("\n")
        for i, r in enumerate(pending, 1):
            panel(f"GENERATING | {i:,}/{len(pending):,} this run", [
                f"Title: {r['title']}",
                f"Subject: {r.get('subject', '(arXiv: title only)')}",
                f"ID: {r['id']} | source: {r['source']} | split: {r['split']}",
            ])
            prompt = make_prompt(r, args.min_words, args.max_words)
            seed = record_seed(args.seed, r["id"])
            with activity(f"Generating {r['id']}"):
                raw, n_tokens = backend.generate(prompt, seed, config)
            text = extract_final(raw, args.model)
            n_words = len(text.split())
            flags = []
            if not text:
                flags.append("empty_final")
            if not args.min_words <= n_words <= args.max_words:
                flags.append("outside_word_range")
            if n_tokens >= args.max_new_tokens:
                flags.append("token_limit_reached")
            result = {
                "id": f"{r['id']}--{args.model}", "human_id": r["id"],
                "title": r["title"], "source": r["source"], "split": r["split"],
                "subject": r.get("subject"), "subject_review_flags": r.get("subject_review_flags", []),
                "subject_reviewed": r.get("subject_reviewed"),
                "generator": args.model, "generator_role": "unseen" if args.model == "gpt-oss" else "seen",
                "label": "ai", "text": text, "raw_text": raw, "n_words": n_words,
                "n_generated_tokens": n_tokens, "quality_flags": flags,
                "prompt": prompt, "record_seed": seed, "generation": config,
                "model_revision": backend.revision,
                "created": datetime.now(timezone.utc).isoformat(),
            }
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            total_tokens += n_tokens
            flagged += bool(flags)
            show_result(result, already_saved + i, len(selected), i, len(pending),
                        time.perf_counter() - started, total_tokens, args.preview_chars)
    panel("GENERATION COMPLETE", [
        f"Newly saved: {len(pending):,} | previously saved: {already_saved:,} | selected total: {len(selected):,}",
        f"New records needing review: {flagged:,} | elapsed: {duration(time.perf_counter() - started)}",
        f"Output: {args.out}",
        "Review quality_flags before using texts in a detector.",
    ])


if __name__ == "__main__":
    main()
