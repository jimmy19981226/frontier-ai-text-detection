"""Generate frontier-model TRAINING passages with Kimi K2.6 on one 8 x A100 node.

Covers all 9,000 train + val titles (8,000 + 1,000), the same titles as the reserved
gpt-oss passages, so a gpt-oss control can be trained on identical titles. Prompts are
copied verbatim from the Llama generation file. The 2,250 GPT-6.2 Astra titles
(data/processed/gpt_astra_prompts.jsonl) are generated first, so a partial run still
contains that subset. Titles are saved once to data/processed/kimi_prompts.jsonl.
Uses the same sampling as the other open generators (temperature 0.8, top-p 0.95, per-title seed). Kimi's thinking mode is
turned off ("Instant mode"), so only the final passage is produced.

Run through scripts/generate_kimi.sbatch (GPU node, offline Hugging Face cache):
  python -m src.data.generate_kimi --pilot     # first train arXiv + Wikipedia title
  python -m src.data.generate_kimi             # everything not yet saved
  python -m src.data.generate_kimi --samples 2 3 4   # extra passages per title

Sample 1 is texts.jsonl. Sample k > 1 writes texts_s<k>.jsonl / failures_s<k>.jsonl and
seeds each title with "<human_id>#s<k>", so every sample is a different passage.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from src.data.generate_gpt import KEEP, PROMPTS_PATH as ASTRA_PROMPTS_PATH, SOURCE_PATH, problem

ROOT = Path(__file__).resolve().parents[2]
PROMPTS_PATH = ROOT / "data/processed/kimi_prompts.jsonl"
OUT_DIR = ROOT / "data/generated/frontier/kimi"
OUT_PATH = OUT_DIR / "texts.jsonl"
FAIL_PATH = OUT_DIR / "failures.jsonl"
MODEL_ID = "moonshotai/Kimi-K2.6"
REVISION = "7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "max_tokens": 1024}
SEED = 42


def sample_paths(k):
    if k == 1:
        return OUT_PATH, FAIL_PATH
    return OUT_DIR / f"texts_s{k}.jsonl", OUT_DIR / f"failures_s{k}.jsonl"


def seed_key(human_id, k):
    return human_id if k == 1 else f"{human_id}#s{k}"


def record_seed(seed, record_id):
    """Same per-title seed rule as src/data/generate.py."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{record_id}".encode()).digest()[:4], "big")


def select_prompts():
    """All train + val titles: the Astra subset first (priority 0), then the rest (priority 1)."""
    if PROMPTS_PATH.exists():
        return [json.loads(l) for l in PROMPTS_PATH.open() if l.strip()]
    pool = {}
    for line in SOURCE_PATH.open():
        r = json.loads(line)
        if r["split"] in ("train", "val"):
            pool[r["human_id"]] = {k: r.get(k) for k in KEEP}
    astra = [json.loads(l)["human_id"] for l in ASTRA_PROMPTS_PATH.open() if l.strip()]
    first = set(astra)
    rows = [dict(pool[h], priority=0) for h in astra]
    rows += [dict(pool[h], priority=1) for h in sorted(pool) if h not in first]
    assert len(rows) == len(pool) == 9000, len(rows)
    with PROMPTS_PATH.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


def load_done(path):
    if not path.exists():
        return set()
    return {json.loads(l)["human_id"] for l in path.open() if l.strip() and json.loads(l).get("text", "").strip()}


def ordered(rows):
    """Priority 0 first; within a priority, interleave the (split, source) groups so partial runs stay balanced."""
    total, seen, position = {}, {}, {}
    for r in rows:
        key = (r["priority"], r["split"], r["source"])
        total[key] = total.get(key, 0) + 1
    for r in rows:
        key = (r["priority"], r["split"], r["source"])
        seen[key] = seen.get(key, 0) + 1
        position[r["human_id"]] = (r["priority"], seen[key] / total[key])
    return sorted(rows, key=lambda r: position[r["human_id"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--limit", type=int, help="Generate at most this many titles this run")
    ap.add_argument("--batch", type=int, default=64, help="Titles per vLLM call; results are saved after each")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.95)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--samples", type=int, nargs="+", default=[1], help="Sample numbers to generate (1 = texts.jsonl)")
    args = ap.parse_args()

    rows = select_prompts()
    if args.pilot:
        rows = [next(r for r in rows if r["split"] == "train" and r["source"] == s) for s in ("arxiv", "wikipedia")]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs = []
    for k in args.samples:
        done = load_done(sample_paths(k)[0])
        todo = ordered([r for r in rows if r["human_id"] not in done])
        if args.limit:
            todo = todo[:args.limit]
        print(f"sample {k}: {len(done)} already saved, {len(todo)} to generate", flush=True)
        if todo:
            jobs.append((k, todo))
    if not jobs:
        return

    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    path = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    started = time.time()
    llm = LLM(model=path, tensor_parallel_size=8, trust_remote_code=True,
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
              max_num_seqs=args.max_num_seqs, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED,
              # vLLM's custom all-reduce crashed during CUDA-graph capture on dw-1-4 (job 16242090)
              disable_custom_all_reduce=True)
    print(f"MODEL LOADED in {time.time() - started:,.0f}s", flush=True)

    for k, todo in jobs:
        out_path, fail_path = sample_paths(k)
        saved = failed = 0
        for start in range(0, len(todo), args.batch):
            batch = todo[start:start + args.batch]
            messages = [[{"role": "user", "content": r["prompt"]}] for r in batch]
            params = [SamplingParams(seed=record_seed(SEED, seed_key(r["human_id"], k)), **SAMPLING) for r in batch]
            t0 = time.time()
            outputs = llm.chat(messages, params, use_tqdm=False, chat_template_kwargs={"thinking": False})
            stamp = datetime.now(timezone.utc).isoformat()
            with out_path.open("a") as ok_fh, fail_path.open("a") as fail_fh:
                for r, out in zip(batch, outputs, strict=True):
                    comp = out.outputs[0]
                    text = comp.text.replace("<think></think>", "").strip()
                    reason = problem(text) or ("hit max_tokens" if comp.finish_reason == "length" else None)
                    if reason:
                        failed += 1
                        fail_fh.write(json.dumps({"human_id": r["human_id"], "sample": k, "reason": reason, "text": text[:300], "created": stamp},
                                                 ensure_ascii=False) + "\n")
                        continue
                    saved += 1
                    rec = {key: r[key] for key in ("human_id", "title", "source", "split", "subject", "prompt")}
                    rec.update(text=text, generator="kimi", generator_role="seen", model_id=MODEL_ID, model_revision=REVISION,
                               thinking=False, sample=k, record_seed=record_seed(SEED, seed_key(r["human_id"], k)), n_generated_tokens=len(comp.token_ids),
                               generation=SAMPLING, created=stamp)
                    ok_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_n = start + len(batch)
            print(f"PROGRESS | sample {k} | {done_n:,}/{len(todo):,} | saved {saved:,} | failed {failed:,} | batch {time.time() - t0:,.0f}s", flush=True)
            if args.pilot:
                for r, out in zip(batch, outputs):
                    print(f"\n===== {r['source']} | {r['title']}\n{out.outputs[0].text.strip()}\n", flush=True)
        print(f"DONE | sample {k} | saved {saved:,} | failed {failed:,}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    main()
