"""Generate held-out (unseen) passages with Claude Opus 5.5 via the Claude Code CLI.

Each prompt runs in a fresh `claude -p --model claude-opus-5-5 --tools ""`
session. The prompt is passed on stdin as the only user message. Sessions run
from an empty temporary directory so no project files or git context get in.

Usage:
  python src/data/generate_claude.py --pilot      # first arXiv + first Wikipedia row
  python src/data/generate_claude.py --workers 4  # everything not yet saved
"""
import argparse
import json
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IN_PATH = ROOT / "data/processed/claude_test_prompts.jsonl"
OUT_PATH = ROOT / "data/generated/frontier/claude/texts.jsonl"
MODEL_ID = "claude-opus-5-5"
CMD = ["claude", "-p", "--model", MODEL_ID, "--tools", ""]


def load_done(path):
    done = set()
    if path.exists():
        for line in path.open():
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("text", "").strip():
                    done.add(r["human_id"])
    return done


def generate(row, workdir, timeout):
    p = subprocess.run(CMD, input=row["prompt"], capture_output=True, text=True,
                       cwd=workdir, timeout=timeout)
    text = p.stdout.strip()
    if p.returncode != 0 or not text:
        raise RuntimeError(f"exit={p.returncode} stderr={p.stderr.strip()[:300]!r} stdout={p.stdout.strip()[:300]!r}")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--ids", nargs="+", help="Only generate these human_ids")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    rows = [json.loads(l) for l in IN_PATH.open() if l.strip()]
    if args.pilot:
        rows = [next(r for r in rows if r["source"] == s) for s in ("arxiv", "wikipedia")]
    if args.ids:
        rows = [r for r in rows if r["human_id"] in set(args.ids)]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(OUT_PATH)
    todo = [r for r in rows if r["human_id"] not in done]
    print(f"{len(done)} already saved, {len(todo)} to generate", flush=True)

    lock = threading.Lock()
    failures = []
    workdir = tempfile.mkdtemp(prefix="claude_gen_")

    def work(row):
        last = None
        for _ in range(args.retries + 1):
            try:
                return row, generate(row, workdir, args.timeout)
            except Exception as e:  # noqa: BLE001
                last = e
        raise RuntimeError(f"{row['human_id']}: {last}")

    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(work, r) for r in todo]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                row, text = f.result()
            except Exception as e:  # noqa: BLE001
                failures.append(str(e))
                print(f"[{i}/{len(todo)}] FAIL {e}", flush=True)
                continue
            rec = {k: row[k] for k in ("human_id", "title", "source", "split", "prompt")}
            rec.update(text=text, generator="claude", generator_role="unseen", model_id=MODEL_ID)
            with lock, OUT_PATH.open("a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(todo)}] ok {row['human_id']}", flush=True)

    print(f"done; {len(failures)} failures", flush=True)
    for msg in failures:
        print("  " + msg)


if __name__ == "__main__":
    main()
