"""Collect per-run test metrics from saved predictions into one CSV.

Reads checkpoints/<run>/run.json and checkpoints/<run>/predictions/<test>.jsonl
(written by src.eval.eval_qwen3) and writes one row per run and test set.
Runs without predictions are skipped.

    python -m src.eval.summarize_results            # writes results/detector_metrics.csv
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TESTS = ("test_seen", "test_unseen", "test_unseen_claude", "test_unseen_claude_length_matched", "test_unseen_sol",
         "test_unseen_sol_length_matched",
         "test_unseen_gpt_oss_length_matched")
FIELDS = ("run", "size", "adapter", "train_data", "seed", "label_smoothing", "test_set", "n_human", "n_ai",
          "macro_f1", "auroc", "ai_recall", "human_fpr")


def train_data(run_name):
    match = re.search(r"-(plus|only)-([a-z0-9-]+?)(?:-ls[0-9.]+)?(?:-s\d+)?$", run_name)
    return "baseline" if match is None else f"{match.group(1)}-{match.group(2)}"


def auroc(labels, scores):
    # Mann-Whitney U with average ranks for ties.
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = labels == 1
    n_pos, n_neg = pos.sum(), (~pos).sum()
    return (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def f1(labels, predicted, cls):
    tp = np.sum((predicted == cls) & (labels == cls))
    fp = np.sum((predicted == cls) & (labels != cls))
    fn = np.sum((predicted != cls) & (labels == cls))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def metrics(path):
    rows = [json.loads(line) for line in path.open()]
    labels = np.array([r["label"] for r in rows])
    predicted = np.array([r["predicted"] for r in rows])
    margins = np.array([r["margin"] for r in rows], dtype=float)
    human, ai = labels == 0, labels == 1
    return {"n_human": int(human.sum()), "n_ai": int(ai.sum()),
            "macro_f1": (f1(labels, predicted, 0) + f1(labels, predicted, 1)) / 2,
            "auroc": auroc(labels, margins),
            "ai_recall": float(np.mean(predicted[ai] == 1)),
            "human_fpr": float(np.mean(predicted[human] == 1))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    ap.add_argument("--out", type=Path, default=ROOT / "results/detector_metrics.csv")
    args = ap.parse_args()

    out_rows = []
    for run_dir in sorted(args.checkpoints.iterdir()):
        manifest, predictions = run_dir / "run.json", run_dir / "predictions"
        if not manifest.is_file() or not predictions.is_dir():
            continue
        settings = json.loads(manifest.read_text())
        for test in TESTS:
            path = predictions / f"{test}.jsonl"
            if not path.is_file():
                continue
            row = {"run": run_dir.name, "size": settings["size"], "adapter": settings.get("adapter", "lora"),
                   "train_data": train_data(run_dir.name), "seed": settings["seed"],
                   "label_smoothing": settings.get("label_smoothing", 0.0), "test_set": test, **metrics(path)}
            for key in ("macro_f1", "auroc", "ai_recall", "human_fpr"):
                row[key] = f"{row[key]:.4f}"
            out_rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"{len(out_rows)} rows from {len({r['run'] for r in out_rows})} runs -> {args.out}")


if __name__ == "__main__":
    main()
