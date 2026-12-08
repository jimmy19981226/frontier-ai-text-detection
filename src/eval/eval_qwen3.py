"""Score a saved Qwen3 checkpoint with python -m src.eval.eval_qwen3."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from peft import PeftConfig, PeftModel
from safetensors import safe_open
from transformers import AutoTokenizer, DataCollatorWithPadding, EvalPrediction

from src.models.qwen3 import MODELS, load_qwen3
from src.train_qwen3 import ai_generators, auroc, classification_loss, metrics, read_split, tokenize


def load_checkpoint(checkpoint, settings, device):
    adapter = PeftConfig.from_pretrained(checkpoint)
    if adapter.task_type != "SEQ_CLS" or adapter.base_model_name_or_path != MODELS[settings["size"]]:
        raise ValueError("Adapter does not match the sequence classifier in run.json")
    # The classifier head is newly initialized when loading the base model.
    # Ensure the adapter export contains the trained replacement weights.
    with safe_open(checkpoint / "adapter_model.safetensors", framework="pt") as weights:
        if not any(key.endswith(".score.weight") for key in weights.keys()):
            raise ValueError("Checkpoint is missing the trained classifier head")
    model, _ = load_qwen3(
        settings["size"], revision=settings["model_commit"], seed=settings["seed"],
        dtype="bfloat16" if device.type == "cuda" else "float32",
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        raise ValueError("The saved tokenizer is missing its padding token")
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, checkpoint, config=adapter, is_trainable=False, torch_device="cpu")
    return model.to(device).eval(), tokenizer


def evaluate(model, tokenizer, passages, labels, max_length, batch_size, device):
    rows = tokenize(passages, labels, tokenizer, max_length)
    collate = DataCollatorWithPadding(tokenizer)
    logits = []
    loss_sum = 0.0
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = collate(rows[start:start + batch_size]).to(device)
            targets = batch.pop("labels")
            outputs = model(**batch)
            loss_sum += classification_loss(outputs, targets, num_items_in_batch=len(rows)).item()
            logits.append(outputs.logits.float().cpu().numpy())
            done = start + len(targets)
            if (start // batch_size + 1) % 100 == 0 or done == len(rows):
                print(f"PROGRESS | {done:,}/{len(rows):,} passages | {done / len(rows):.1%}", flush=True)
    predictions = np.concatenate(logits)
    actual = np.asarray(labels)
    scores = metrics(EvalPrediction(predictions=predictions, label_ids=actual))
    # Rows are true classes and columns are predicted classes (human=0, AI=1).
    confusion = np.bincount(2 * actual + predictions.argmax(axis=1), minlength=4).reshape(2, 2)
    # The AI-minus-human logit ranks passages independently of the argmax cutoff.
    margin = predictions[:, 1] - predictions[:, 0]
    return {"loss": loss_sum, **scores, "auroc": auroc(margin, actual)}, confusion, margin


def read_rows(path):
    # Same row order as read_split, which skips only blank lines.
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def save_predictions(path, rows, margin):
    # One line per passage, in data-file order, for error analysis.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as out:
        for row, value in zip(rows, margin, strict=True):
            predicted = int(value > 0)
            out.write(json.dumps({
                "id": row.get("id"), "human_id": row.get("human_id"), "title": row.get("title"),
                "source": row.get("source", "unknown"), "generator": row.get("generator"),
                "n_words": row.get("n_words"), "label": row["label"], "predicted": predicted,
                "correct": predicted == row["label"], "margin": round(float(value), 4),
            }, ensure_ascii=False) + "\n")
    print(f"\nPredictions saved to {path} ({len(rows):,} rows)", flush=True)


def print_domains(sources, labels, margin):
    sources, labels, predicted = np.asarray(sources), np.asarray(labels), (margin > 0).astype(int)
    print(f"\nBY DOMAIN (argmax cutoff)")
    print(f"{'Domain':<12} {'Human':>6} {'AI':>6} {'Accuracy':>9} {'Human FPR':>10} {'AI recall':>10} {'AUROC':>7}")
    for domain in sorted(set(sources)):
        keep = sources == domain
        y, p = labels[keep], predicted[keep]
        human, ai = y == 0, y == 1
        fpr = f"{p[human].mean():.2%}" if human.any() else "—"
        recall = f"{p[ai].mean():.2%}" if ai.any() else "—"
        area = f"{auroc(margin[keep], y):.4f}" if human.any() and ai.any() else "—"
        print(f"{domain:<12} {human.sum():>6,} {ai.sum():>6,} {np.mean(p == y):>9.2%} {fpr:>10} {recall:>10} {area:>7}")


def print_results(split, scores, confusion, elapsed):
    human_correct, human_flagged = confusion[0]
    ai_missed, ai_detected = confusion[1]
    total = int(confusion.sum())

    print(f"\nRESULT | {split} | {total:,} passages")
    print("-" * 51)
    print(f"{'Actual label':<19} {'Predicted human':>15} {'Predicted AI':>15}")
    print(f"{'Human':<19} {human_correct:>15,} {human_flagged:>15,}")
    print(f"{'AI':<19} {ai_missed:>15,} {ai_detected:>15,}")
    print("-" * 51)
    print(f"{'Macro-F1':<26} {scores['macro_f1']:.4f}")
    print(f"{'AI-class F1':<26} {scores['f1']:.4f}")
    print(f"{'Accuracy':<26} {scores['accuracy']:.2%}")
    print(f"{'Human false-positive rate':<26} {scores['human_fpr']:.2%}")
    print(f"{'AI recall':<26} {ai_detected / (ai_detected + ai_missed):.2%}")
    print(f"{'AUROC':<26} {scores['auroc']:.4f}")
    print(f"{'Cross-entropy loss':<26} {scores['loss']:.6g}")
    print(f"{'Scoring time':<26} {elapsed:,.1f}s ({total / elapsed:,.1f} passages/s)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Adapter directory, typically RUN_DIR/best")
    parser.add_argument("--data", type=Path, required=True, help="Labeled evaluation JSONL, including a validation subset")
    parser.add_argument("--split", required=True, choices=("val", "test_seen", "test_unseen"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--save-predictions", type=Path, metavar="JSONL",
                        help="Also write one prediction per passage (label, predicted, AI-minus-human margin)")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        parser.error("request a GPU with native BF16 support or use --device cpu")
    device = torch.device(args.device)
    manifest = args.checkpoint.parent / "run.json"
    try:
        settings = json.loads(manifest.read_text())
        split = "val" if args.split == "val" else "test"
        passages, labels, _, _ = read_split(args.data, split, unseen=args.split == "test_unseen")
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        split_name = f"test_unseen ({ai_generators(args.data)})" if args.split == "test_unseen" else args.split
        print(f"\nQWEN3-{settings['size']} EVALUATION | {split_name}")
        print(f"  Dataset      {args.data} | {labels.count(0):,} human / {labels.count(1):,} AI")
        print(f"  Checkpoint   {args.checkpoint}")
        print(f"  Revision     {settings['model_commit'] or 'local checkpoint'}")
        print(f"  Device       {device_name} | batch {args.batch_size} | max {settings['max_length']} tokens")
        print("  Loading model and tokenizer...", flush=True)
        model, tokenizer = load_checkpoint(args.checkpoint, settings, device)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    started = perf_counter()
    scores, confusion, margin = evaluate(model, tokenizer, passages, labels, settings["max_length"],
                                         args.batch_size, device)
    print_results(split_name, scores, confusion, perf_counter() - started)
    rows = read_rows(args.data)
    print_domains([row.get("source", "unknown") for row in rows], labels, margin)
    if args.save_predictions:
        save_predictions(args.save_predictions, rows, margin)


if __name__ == "__main__":
    main()
