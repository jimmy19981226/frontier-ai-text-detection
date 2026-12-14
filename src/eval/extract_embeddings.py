"""Save each detector's passage representation (the input to its score layer).

For a fixed sample of passages (the same for every detector), records the final
hidden state at the last non-padding token -- the 2,048-dim vector (Qwen3-1.7B)
that the classifier head reads -- plus the AI-minus-human margin, and the head's
decision direction (score weight for AI minus weight for human).

  python -m src.eval.extract_embeddings --runs qwen3-1.7b-lora-e1 qwen3-1.7b-lora-e1-plus-kimi
Writes report/embeddings/<run>.npz.
"""
import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

from src.eval.eval_qwen3 import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data/cleaned"
OUT_DIR = ROOT / "report/embeddings"
PER_GROUP = 300
# group name -> (file, row filter)
GROUPS = {
    "human": ("test_unseen_claude.jsonl", lambda r: r["label"] == 0),
    "weak AI": ("test_seen.jsonl", lambda r: r["label"] == 1),
    "gpt-oss": ("test_unseen.jsonl", lambda r: r["label"] == 1),
    "Claude": ("test_unseen_claude.jsonl", lambda r: r["label"] == 1),
    "Kimi": ("val_only_kimi.jsonl", lambda r: r["label"] == 1),
}


def sample_passages(seed=42):
    """PER_GROUP passages per group, half arXiv and half Wikipedia; weak AI is balanced across its four generators."""
    rng = random.Random(seed)
    rows = []
    for group, (name, keep) in GROUPS.items():
        pool = sorted((r for r in map(json.loads, (CLEANED / name).open()) if keep(r)), key=lambda r: r["id"])
        strata = {}
        for r in pool:
            key = (r["source"], r["generator"]) if group == "weak AI" else (r["source"],)
            strata.setdefault(key, []).append(r)
        per = PER_GROUP // len(strata)
        for key in sorted(strata):
            for r in rng.sample(strata[key], per):
                rows.append({"id": r["id"], "group": group, "source": r["source"],
                             "generator": r.get("generator") or "human", "text": r["text"]})
    return rows


def score_module(model):
    hits = [m for n, m in model.named_modules() if n.endswith(".score")]
    if len(hits) != 1:
        raise RuntimeError(f"expected one score module, found {len(hits)}")
    return hits[0]


def extract(model, tokenizer, rows, device, batch_size, max_length):
    captured = {}
    hook = score_module(model).register_forward_hook(lambda _m, inputs, _o: captured.__setitem__("h", inputs[0]))
    vectors, margins = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            texts = [r["text"] for r in rows[start:start + batch_size]]
            batch = tokenizer(texts, truncation=True, max_length=max_length, padding=True, return_tensors="pt").to(device)
            logits = model(**batch).logits.float()
            last = batch["attention_mask"].sum(dim=1) - 1  # right padding: last real token
            h = captured["h"][torch.arange(len(texts), device=device), last].float()
            vectors.append(h.cpu().numpy())
            margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    hook.remove()
    return np.concatenate(vectors), np.concatenate(margins)


def head_direction(model):
    module = score_module(model)
    weights = [p for n, p in module.named_parameters() if n.endswith("weight") and "modules_to_save" in n] or \
              [p for n, p in module.named_parameters() if n.endswith("weight")]
    w = weights[0].detach().float().cpu().numpy()
    return w[1] - w[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Checkpoint directory names under checkpoints/")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=512)
    args = ap.parse_args()
    device = torch.device("cuda")
    rows = sample_passages()
    print(f"{len(rows)} passages: " + ", ".join(f"{g} {sum(r['group'] == g for r in rows)}" for g in GROUPS), flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        run_dir = ROOT / "checkpoints" / run
        settings = json.loads((run_dir / "run.json").read_text())
        model, tokenizer = load_checkpoint(run_dir / "best", settings, device)
        vectors, margins = extract(model, tokenizer, rows, device, args.batch_size, args.max_length)
        direction = head_direction(model)
        # Sanity check: the hooked vector times the head direction reproduces the margin.
        recon = vectors @ direction
        err = float(np.max(np.abs((recon - recon.mean()) - (margins - margins.mean()))))
        np.savez_compressed(OUT_DIR / f"{run}.npz", vectors=vectors.astype(np.float32), margins=margins, direction=direction,
                            group=np.array([r["group"] for r in rows]), source=np.array([r["source"] for r in rows]),
                            generator=np.array([r["generator"] for r in rows]), ids=np.array([r["id"] for r in rows]))
        acc = {g: float(np.mean(margins[[r["group"] == g for r in rows]] > 0)) for g in GROUPS}
        print(f"{run}: dim {vectors.shape[1]} | margin check max error {err:.3f} | share called AI: "
              + ", ".join(f"{g} {v:.0%}" for g, v in acc.items()), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
