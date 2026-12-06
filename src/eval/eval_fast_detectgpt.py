"""Zero-shot Fast-DetectGPT baseline with python -m src.eval.eval_fast_detectgpt.

The untuned Qwen3 causal language model reads only the passage text, truncated
to the fine-tuning token limit, and both samples and scores it (the analytic
Fast-DetectGPT criterion, Bao et al., https://arxiv.org/abs/2310.05130).
Higher scores mean more likely AI. The decision threshold maximizes validation
macro-F1 and is reused unchanged on the test splits.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, EvalPrediction

from src.models.qwen3 import MODELS
from src.train_qwen3 import ai_generators, metrics, read_split


def fast_detectgpt_scores(model, tokenizer, passages, max_length, batch_size, device):
    scores = []
    with torch.inference_mode():
        for start in range(0, len(passages), batch_size):
            batch = tokenizer(passages[start:start + batch_size], truncation=True, max_length=max_length,
                              padding=True, return_tensors="pt").to(device)
            logits = model(**batch).logits[:, :-1].float()
            targets = batch["input_ids"][:, 1:]
            mask = batch["attention_mask"][:, 1:].float()
            log_probs = logits.log_softmax(-1)
            del logits
            probs = log_probs.exp()
            observed = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            expected = (probs * log_probs).sum(-1)
            variance = (probs * log_probs.square()).sum(-1) - expected.square()
            del log_probs, probs
            score = ((observed - expected) * mask).sum(1) / (variance * mask).sum(1).sqrt()
            scores.append(score.cpu())
            done = min(start + batch_size, len(passages))
            if (start // batch_size + 1) % 100 == 0 or done == len(passages):
                print(f"SCORING | {done:,}/{len(passages):,} passages", flush=True)
    scores = torch.cat(scores).numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite scores; passages need at least two tokens")
    return scores


def auroc(scores, labels):
    # Mann-Whitney statistic with average ranks for ties.
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    edges = np.flatnonzero(np.diff(sorted_scores)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(scores)]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2
    positives = labels == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def best_threshold(scores, labels):
    # Try a cut between every pair of distinct scores; predict AI above it.
    distinct = np.unique(scores)
    candidates = np.r_[distinct[0] - 1, (distinct[:-1] + distinct[1:]) / 2, distinct[-1] + 1]
    best = max(candidates, key=lambda t: classify(scores, labels, t)["macro_f1"])
    return float(best)


def classify(scores, labels, threshold):
    # Two-column logits let the shared argmax metrics apply unchanged.
    logits = np.stack([np.full_like(scores, threshold), scores], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return metrics(EvalPrediction(predictions=logits, label_ids=labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--val", type=Path, required=True, help="Validation JSONL used to choose the threshold")
    parser.add_argument("--test-seen", type=Path, help="Optional seen-generator test JSONL")
    parser.add_argument("--test-unseen", type=Path, nargs="+", default=[],
                        help="Optional unseen-generator test JSONL files (gpt-oss, claude, ...)")
    parser.add_argument("--size", choices=MODELS, default="1.7B")
    parser.add_argument("--revision", help="Hugging Face commit; match run.json model_commit")
    parser.add_argument("--max-length", type=int, default=512, help="Passage token limit, as in fine-tuning")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 2:
        parser.error("--batch-size must be positive and --max-length at least 2")
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        parser.error("request a GPU with native BF16 support or use --device cpu")
    device = torch.device(args.device)
    splits = [("val", args.val, False), ("test_seen", args.test_seen, False)]
    splits += [(f"test_unseen ({ai_generators(path)}) {path.name}", path, True) for path in args.test_unseen]
    try:
        data = {name: read_split(path, "val" if name == "val" else "test", unseen=unseen)
                for name, path, unseen in splits if path is not None}
        print(f"Loading {MODELS[args.size]} causal LM | Fast-DetectGPT | {device}", flush=True)
        load_args = {"revision": args.revision, "local_files_only": True}
        tokenizer = AutoTokenizer.from_pretrained(MODELS[args.size], padding_side="right", **load_args)
        model = AutoModelForCausalLM.from_pretrained(
            MODELS[args.size], dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, **load_args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device).eval()

    threshold = None
    for name, (passages, labels, _, _) in data.items():
        scores = fast_detectgpt_scores(model, tokenizer, passages, args.max_length, args.batch_size, device)
        labels = np.asarray(labels)
        if threshold is None:
            threshold = best_threshold(scores, labels)
            print(f"THRESHOLD | {threshold:.4f} | chosen on validation macro-F1", flush=True)
        result = classify(scores, labels, threshold)
        print(f"RESULT | Fast-DetectGPT {args.size} | {name} | {len(labels):,} passages "
              f"| macro-F1 {result['macro_f1']:.4f} | AI F1 {result['f1']:.4f} "
              f"| accuracy {result['accuracy']:.1%} | human FPR {result['human_fpr']:.1%} "
              f"| AUROC {auroc(scores, labels):.4f}", flush=True)


if __name__ == "__main__":
    main()
