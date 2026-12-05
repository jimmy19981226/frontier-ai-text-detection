"""Score a saved Qwen3 checkpoint with python -m src.eval.eval_qwen3."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from peft import PeftConfig, PeftModel
from safetensors import safe_open
from transformers import AutoTokenizer, DataCollatorWithPadding, EvalPrediction

from src.models.qwen3 import MODELS, load_qwen3
from src.train_qwen3 import classification_loss, metrics, read_split, tokenize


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
                print(f"EVALUATION | {done:,}/{len(rows):,} passages", flush=True)
    scores = metrics(EvalPrediction(predictions=np.concatenate(logits), label_ids=np.asarray(labels)))
    return {"loss": loss_sum, **scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Adapter directory, typically RUN_DIR/best")
    parser.add_argument("--data", type=Path, required=True, help="Labeled evaluation JSONL, including a validation subset")
    parser.add_argument("--split", required=True, choices=("val", "test_seen", "test_unseen"))
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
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
        print(f"Loading {args.checkpoint} | {args.split} | {device}", flush=True)
        model, tokenizer = load_checkpoint(args.checkpoint, settings, device)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    scores = evaluate(model, tokenizer, passages, labels, settings["max_length"], args.batch_size, device)
    print(f"RESULT | {args.split} | {len(labels):,} passages | loss {scores['loss']:.4f} "
          f"| macro-F1 {scores['macro_f1']:.4f} | AI F1 {scores['f1']:.4f} "
          f"| accuracy {scores['accuracy']:.1%} | human FPR {scores['human_fpr']:.1%}")


if __name__ == "__main__":
    main()
