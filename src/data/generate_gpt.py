"""Generate frontier-model passages with GPT via the Codex CLI.

Two modes:
  default   GPT-6.2 Astra TRAINING passages on train/validation titles
  --unseen  GPT-6.2 Sol held-out TEST passages on the same 1,000 test titles and
            prompts as the Claude test (data/processed/claude_test_prompts.jsonl),
            saved to data/generated/frontier/sol/

Each prompt runs in a fresh `codex --no-daemon exec` session (read-only sandbox,
ephemeral, low reasoning effort) started from a new empty temporary directory.
The prompt is piped on stdin as the only user message; only the final message
(saved with -o) is kept.

Prompts are copied verbatim from the Llama generation file, so every generator
received exactly the same instructions. The selected titles are saved once to
data/processed/gpt_astra_prompts.jsonl and reused, so the gpt-oss control can
use the same titles.

Usage:
  python src/data/generate_gpt.py --pilot      # first train arXiv + Wikipedia row
  python src/data/generate_gpt.py --workers 2  # everything not yet saved
  python src/data/generate_gpt.py --unseen --pilot     # Sol: first arXiv + Wikipedia test row
  python src/data/generate_gpt.py --unseen --workers 4 # Sol: all test titles not yet saved
"""
import argparse
import json
import random
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_PATH = ROOT / "data/generated/llama/texts.jsonl"
PROMPTS_PATH = ROOT / "data/processed/gpt_astra_prompts.jsonl"
OUT_DIR = ROOT / "data/generated/frontier/gpt"
OUT_PATH = OUT_DIR / "texts.jsonl"
FAIL_PATH = OUT_DIR / "failures.jsonl"
MODEL_ID = "gpt-6.2-astra"
UNSEEN_PROMPTS_PATH = ROOT / "data/processed/claude_test_prompts.jsonl"
UNSEEN_OUT_DIR = ROOT / "data/generated/frontier/sol"
UNSEEN_MODEL_ID = "gpt-6.2-sol"
EFFORT = "low"
COUNTS = {("train", "arxiv"): 1000, ("train", "wikipedia"): 1000,
          ("val", "arxiv"): 125, ("val", "wikipedia"): 125}
SEED = 42
KEEP = ("human_id", "title", "source", "split", "subject", "prompt")
REFUSAL = re.compile(r"^(i can['’]?t|i cannot|i['’]m sorry|sorry,|i am unable|i['’]m unable)", re.I)
PREAMBLE = re.compile(r"^(here is|here['’]s|sure[,!]|certainly[,!])", re.I)


def select_prompts():
    if PROMPTS_PATH.exists():
        return [json.loads(l) for l in PROMPTS_PATH.open() if l.strip()]
    groups = {key: [] for key in COUNTS}
    for line in SOURCE_PATH.open():
        r = json.loads(line)
        key = (r["split"], r["source"])
        if key in groups:
            groups[key].append({k: r.get(k) for k in KEEP})
    rows = []
    for key, k in COUNTS.items():
        pool = sorted(groups[key], key=lambda r: r["human_id"])
        rows += random.Random(SEED).sample(pool, k)
    PROMPTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PROMPTS_PATH.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def load_done(path):
    done = set()
    if path.exists():
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                if r.get("text", "").strip():
                    done.add(r["human_id"])
    return done


def problem(text):
    """Return a reason the output must not be saved as a passage, or None."""
    if not text:
        return "empty output"
    first = text.lstrip()[:80]
    if REFUSAL.match(first):
        return "refusal"
    if PREAMBLE.match(first):
        return "preamble"
    if re.search(r"^\s*#", text, re.M) or "**" in text or re.search(r"^\s*[-*] ", text, re.M):
        return "markdown"
    return None


def generate(row, timeout, model_id=MODEL_ID):
    with tempfile.TemporaryDirectory(prefix="gpt_gen_") as workdir:
        out_file = Path(workdir) / "last_message.txt"
        cmd = ["codex", "--no-daemon", "exec", "--ephemeral", "--skip-git-repo-check",
               "-s", "read-only", "-m", model_id, "-c", f'model_reasoning_effort="{EFFORT}"',
               "-o", str(out_file), "-"]
        p = subprocess.run(cmd, input=row["prompt"], capture_output=True, text=True,
                           cwd=workdir, timeout=timeout)
        text = out_file.read_text().strip() if out_file.exists() else ""
        if p.returncode != 0:
            raise RuntimeError(f"exit={p.returncode} stderr={p.stderr.strip()[-400:]!r}")
        return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unseen", action="store_true",
                    help="GPT-6.2 Sol on the Claude test titles (held-out test set) instead of Astra training data")
    ap.add_argument("--pilot", action="store_true", help="First arXiv row and first Wikipedia row")
    ap.add_argument("--ids", nargs="+", help="Only generate these human_ids")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    if args.unseen:
        model_id, out_dir, generator, role = UNSEEN_MODEL_ID, UNSEEN_OUT_DIR, "sol", "unseen"
        rows = [json.loads(l) for l in UNSEEN_PROMPTS_PATH.open() if l.strip()]
        counts = {}
        for r in rows:
            counts[(r["split"], r["source"])] = counts.get((r["split"], r["source"]), 0) + 1
        prompts_path = UNSEEN_PROMPTS_PATH
    else:
        model_id, out_dir, generator, role = MODEL_ID, OUT_DIR, "gpt", "seen"
        rows, counts, prompts_path = select_prompts(), COUNTS, PROMPTS_PATH
    out_path, fail_path = out_dir / "texts.jsonl", out_dir / "failures.jsonl"
    print(f"{model_id}: {len(rows)} titles in {prompts_path.relative_to(ROOT)}", flush=True)
    if args.pilot:
        first_split = rows[0]["split"]
        rows = [next(r for r in rows if r["split"] == first_split and r["source"] == s)
                for s in ("arxiv", "wikipedia")]
    if args.ids:
        rows = [r for r in rows if r["human_id"] in set(args.ids)]

    out_dir.mkdir(parents=True, exist_ok=True)
    done = load_done(out_path)
    todo = [r for r in rows if r["human_id"] not in done]
    # Interleave the four (split, source) groups in proportion to their size so
    # the saved data stays balanced whenever a run is paused by usage limits.
    position, seen = {}, {}
    for r in rows:
        key = (r["split"], r["source"])
        seen[key] = seen.get(key, 0) + 1
        position[r["human_id"]] = seen[key] / counts[key]
    todo.sort(key=lambda r: position[r["human_id"]])
    print(f"{len(done)} already saved, {len(todo)} to generate", flush=True)

    lock = threading.Lock()
    failures = []

    def work(row):
        last = None
        for _ in range(args.retries + 1):
            try:
                text = generate(row, args.timeout, model_id)
            except Exception as e:  # noqa: BLE001
                last = str(e)
                continue
            reason = problem(text)
            if reason is None:
                return row, text, None
            last = f"{reason}: {text[:200]!r}"
        return row, None, last

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for i, f in enumerate(as_completed(futs), 1):
            row, text, error = f.result()
            stamp = datetime.now(timezone.utc).isoformat()
            if error:
                failures.append(f"{row['human_id']}: {error}")
                with lock, fail_path.open("a") as fh:
                    fh.write(json.dumps({"human_id": row["human_id"], "reason": error, "created": stamp},
                                        ensure_ascii=False) + "\n")
                print(f"[{i}/{len(todo)}] FAIL {row['human_id']}: {error[:300]}", flush=True)
                if "usage" in error.lower() or "limit" in error.lower():
                    print("Possible usage limit reached; stop and resume later.", flush=True)
                continue
            rec = {k: row[k] for k in ("human_id", "title", "source", "split", "prompt")}
            rec.update(text=text, generator=generator, generator_role=role, model_id=model_id,
                       reasoning_effort=EFFORT, created=stamp)
            with lock, out_path.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(todo)}] ok {row['human_id']} ({len(text.split())} words)", flush=True)

    print(f"done; {len(failures)} failures", flush=True)
    for msg in failures:
        print("  " + msg)


if __name__ == "__main__":
    main()
