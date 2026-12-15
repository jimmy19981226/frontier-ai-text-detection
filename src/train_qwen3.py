"""Train from cleaned JSONL using python -m src.train_qwen3 --help."""
from functools import partial
import argparse
import hashlib
import json
import os
from importlib.util import find_spec
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import DataCollatorWithPadding, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_callback import PrinterCallback
from transformers.trainer_utils import get_last_checkpoint

from src.models.qwen3 import MODELS, load_qwen3


UNSEEN_GENERATORS = ("gpt-oss", "claude", "sol")
# Experiment 2 adds one extra training generator (rows marked generator_role "seen").
SEEN_GENERATORS = ("llama", "gemma", "olmo", "phi", "gpt-oss", "kimi", "kimi-s2", "kimi-s3", "kimi-s4", "gpt")
ADAPTER_NAMES = {"lora": "LoRA", "dora": "DoRA"}


def ai_generators(path):
    """Return the AI generator names in a JSONL file, e.g. 'gpt-oss'."""
    names = set()
    with Path(path).open() as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if row.get("label") == 1:
                    names.add(row.get("generator"))
    return ", ".join(sorted(names))


def read_split(path, split, *, unseen=False):
    passages, labels, titles, examples = [], [], set(), set()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_no, line in enumerate(source, 1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            where = f"{path}:{line_no}"
            label = row.get("label")
            if type(label) is not int or label not in (0, 1) or row.get("split") != split:
                raise ValueError(f"{where}: expected an integer label 0/1 and split {split}")
            title, passage = row.get("title"), row.get("text")
            if not all(isinstance(s, str) and s.strip() for s in (title, passage)):
                raise ValueError(f"{where}: missing title or passage")
            generator = row.get("generator")
            allowed = UNSEEN_GENERATORS if unseen else SEEN_GENERATORS
            if label == 0:
                allowed = (None, "human")
            if generator not in allowed or (row.get("generator_role") == "unseen" and not unseen):
                raise ValueError(f"{where}: unexpected generator {generator!r} for label {label}")
            title = title.strip().casefold()
            key = (title, label, generator)
            if key in examples:
                raise ValueError(f"{where}: duplicate title for this class and generator")
            examples.add(key)
            titles.add(title)
            passages.append(passage)
            labels.append(label)
    if set(labels) != {0, 1}:
        raise ValueError(f"{path}: both human and AI examples are required")
    print(f"{split.upper()} | human {labels.count(0):,} | AI {labels.count(1):,} | titles {len(titles):,}", flush=True)
    return passages, labels, titles, digest.hexdigest()


def tokenize(passages, labels, tokenizer, max_length):
    rows = []
    for start in range(0, len(labels), 256):
        batch = tokenizer(passages[start:start + 256], truncation=True, max_length=max_length)
        for i, token_ids in enumerate(batch["input_ids"]):
            rows.append({"input_ids": token_ids, "attention_mask": batch["attention_mask"][i],
                         "labels": labels[start + i]})
    return rows


def classification_loss(outputs, labels, num_items_in_batch=None, label_smoothing=0.0):
    # Normalize across the whole accumulated batch, including a short last batch.
    count = labels.numel() if num_items_in_batch is None else num_items_in_batch
    return torch.nn.functional.cross_entropy(outputs.logits.float(), labels, reduction="sum",
                                             label_smoothing=label_smoothing) / count


def metrics(prediction):
    logits = prediction.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    predicted = logits.argmax(axis=1)
    actual = prediction.label_ids
    tp = np.sum((predicted == 1) & (actual == 1))
    fp = np.sum((predicted == 1) & (actual == 0))
    fn = np.sum((predicted == 0) & (actual == 1))
    tn = np.sum((predicted == 0) & (actual == 0))
    ai_f1 = 2 * tp / (2 * tp + fp + fn)
    human_f1 = 2 * tn / (2 * tn + fp + fn)
    return {
        "accuracy": float(np.mean(predicted == actual)),
        "f1": float(ai_f1),
        "macro_f1": float((ai_f1 + human_f1) / 2),
        "human_fpr": float(fp / (fp + tn)),
    }


def auroc(scores, labels):
    """Mann-Whitney AUROC with average ranks for ties; higher scores mean AI."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    edges = np.flatnonzero(np.diff(sorted_scores)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(scores)]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2
    positives = labels == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


class Progress(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        step = f"epoch {state.epoch or 0:.2f} | step {state.global_step:,}/{state.max_steps:,}"
        if "eval_loss" in logs:
            print(f"VALIDATION | {step} | loss {logs['eval_loss']:.4f} "
                  f"| macro-F1 {logs['eval_macro_f1']:.4f} | AI F1 {logs['eval_f1']:.4f} "
                  f"| accuracy {logs['eval_accuracy']:.1%} | human FPR {logs['eval_human_fpr']:.1%}", flush=True)
        elif "loss" in logs:
            print(f"TRAIN | {step} | loss {logs['loss']:.4f} | LR {logs['learning_rate']:.2e}", flush=True)

    def on_save(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            print(f"SAVED | {args.output_dir}/checkpoint-{state.global_step} | best validation macro-F1 {state.best_metric}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=MODELS, default="1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--adapter", choices=("lora", "dora"), default="lora",
                        help="Adapter type; DoRA uses the same rank, alpha, and target modules as LoRA")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--tensorboard", action="store_true", help="Record live metrics for TensorBoard")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Cross-entropy label smoothing in [0, 1); 0.1 trains toward 95%% instead of 100%% confidence")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="Run only N optimizer steps to measure peak GPU memory and speed; "
                             "skips evaluation and saves nothing")
    args = parser.parse_args()
    if args.tensorboard and find_spec("tensorboard") is None:
        parser.error("--tensorboard requires TensorBoard. Run python -m pip install tensorboard on the login node.")
    if args.profile_steps < 0 or (args.profile_steps and args.resume):
        parser.error("--profile-steps must be positive and cannot be combined with --resume")
    if not 0 <= args.label_smoothing < 1:
        parser.error("--label-smoothing must be in [0, 1)")
    if min(args.epochs, args.batch_size, args.accumulation, args.max_length, args.log_steps, args.lr) <= 0:
        parser.error("training sizes, intervals, and learning rate must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error("request a GPU with native BF16 support")
    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("this training entry point expects one visible GPU")

    train, y_train, train_titles, train_hash = read_split(args.train, "train")
    val, y_val, val_titles, val_hash = read_split(args.val, "val")
    if train_titles & val_titles:
        parser.error("train and validation share titles")
    checkpoint = None
    manifest = args.out / "run.json"
    if args.resume:
        checkpoint = get_last_checkpoint(str(args.out)) if args.out.is_dir() else None
        if not checkpoint or not manifest.is_file():
            parser.error("resume requires an existing run and checkpoint")
    elif not args.profile_steps and args.out.exists() and any(args.out.iterdir()):
        parser.error("choose an empty output directory or use --resume")

    print(f"Loading Qwen3-{args.size} | BF16 {ADAPTER_NAMES[args.adapter]} | GPU {torch.cuda.get_device_name()} | "
          f"effective batch {args.batch_size * args.accumulation} | output {args.out}", flush=True)
    model_id = MODELS[args.size]
    revision = args.revision
    if not Path(model_id).is_dir():
        snapshot = snapshot_download(model_id, revision=revision, local_files_only=True)
        revision = Path(snapshot).name
    model, tokenizer = load_qwen3(args.size, revision=revision, seed=args.seed, use_lora=True,
                                 use_dora=args.adapter == "dora")
    model.print_trainable_parameters()
    settings = {k: v for k, v in vars(args).items()
                if k not in ("train", "val", "out", "resume", "log_steps", "tensorboard", "profile_steps")}
    settings.update(train_sha256=train_hash, val_sha256=val_hash, model_commit=revision,
                    metric_for_best_model="macro_f1")
    saved = json.loads(manifest.read_text()) if args.resume else None
    if saved is not None:
        saved.setdefault("adapter", "lora")  # runs saved before --adapter existed used LoRA
        saved.setdefault("label_smoothing", 0.0)  # runs saved before --label-smoothing existed
    if args.resume and settings != saved:
        parser.error("data or training settings changed since checkpoint")

    profiling = args.profile_steps > 0
    args.out.mkdir(parents=True, exist_ok=True)
    # transformers 5 removed TrainingArguments(logging_dir=...); its TensorBoard
    # callback reads this variable when the Trainer is created.
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(args.out / "tensorboard")
    training = TrainingArguments(
        output_dir=str(args.out), num_train_epochs=args.epochs, seed=args.seed,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulation, bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", learning_rate=args.lr, warmup_steps=0.05,
        lr_scheduler_type="linear", max_grad_norm=1.0, logging_steps=args.log_steps,
        logging_first_step=True, disable_tqdm=True,
        report_to="tensorboard" if args.tensorboard and not profiling else "none",
        eval_strategy="no" if profiling else "epoch", save_strategy="no" if profiling else "epoch",
        save_total_limit=2, max_steps=args.profile_steps or -1,
        load_best_model_at_end=not profiling, metric_for_best_model=settings["metric_for_best_model"],
        greater_is_better=True,
        label_names=["labels"],
    )
    trainer = Trainer(model=model, args=training, processing_class=tokenizer,
                      train_dataset=tokenize(train, y_train, tokenizer, args.max_length),
                      eval_dataset=tokenize(val, y_val, tokenizer, args.max_length),
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics,
                      compute_loss_func=partial(classification_loss, label_smoothing=args.label_smoothing),
                      callbacks=[Progress()])
    trainer.remove_callback(PrinterCallback)
    torch.cuda.reset_peak_memory_stats()
    if profiling:
        print(f"PROFILE | {args.profile_steps} optimizer steps | no evaluation or checkpoints", flush=True)
        result = trainer.train()
        per_step = result.metrics["train_runtime"] / args.profile_steps
        steps_per_epoch = -(-len(y_train) // (args.batch_size * args.accumulation))
        print(f"PROFILE RESULT | peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
              f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved | {per_step:.2f} s/step "
              f"| about {per_step * steps_per_epoch / 3600:.1f} h per epoch ({steps_per_epoch:,} steps), "
              f"excluding validation", flush=True)
        return
    if not args.resume:
        manifest.write_text(json.dumps(settings, indent=2))
    print(f"Starting training | resume checkpoint {checkpoint or 'none'}", flush=True)
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(args.out / "best"))
    print(f"DONE | best validation macro-F1 {trainer.state.best_metric:.4f} | {args.out / 'best'}", flush=True)
    print(f"PEAK GPU MEMORY | {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved (this job only)", flush=True)


if __name__ == "__main__":
    main()
