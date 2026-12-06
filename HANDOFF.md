# Project Handoff

Updated December 6, 2026. Run `git status --short --branch` before editing. Dataset files and evaluation logs are local to this checkout. Update this file when handing off to another assistant.

## Verified results

| Detector | Split | Passages | Macro-F1 | Accuracy | Human false-positive rate |
|---|---|---:|---:|---:|---:|
| Qwen3-1.7B BF16 LoRA | Validation | 4,998 | 1.0000 | 100% | 0% |
| Qwen3-1.7B BF16 LoRA | Unseen gpt-oss | 2,000 | 0.9885 | 98.85% | 0.10% |
| Qwen3-1.7B Fast-DetectGPT | Validation | 4,998 | 0.6397 | 77.0% | 57.9% |
| Qwen3-1.7B Fast-DetectGPT | Unseen gpt-oss | 2,000 | 0.4495 | 45.0% | 58.0% |

- Official LoRA training job `16095610` completed in 3:21:57. The adapter at `checkpoints/qwen3-1.7b-lora/best/` matches epoch 1, step 2,499. Training log is `logs/train-qwen3-1p7b-16095610.log`.
- The unseen LoRA test detected 978 of 1,000 gpt-oss passages and flagged 1 of 1,000 human passages. Results printed before interactive allocation `16101559` expired.
- Fast-DetectGPT chose cutoff `-10.4313` on validation and reused it for the unseen test. AUROC was 0.7398 on validation and 0.4349 on unseen gpt-oss. See `logs/eval-fast-detectgpt-1p7b-16126359.log`.
- Section 12 of `CS674_Pipeline_Notes.docx` records the official training and evaluation results. Add one row per detector and evaluated split.

## Local datasets

| Path | Contents and status |
|---|---|
| `data/cleaned/train.jsonl` and `data/cleaned/val.jsonl` | Official detector training and validation data |
| `data/cleaned/test_seen.jsonl` | Full seen-generator test |
| `data/cleaned/test_unseen.jsonl` | Full unseen gpt-oss test with 1,000 human and 1,000 AI passages |
| `data/cleaned/test_unseen_gpt_oss_length_matched.jsonl` | 324 exact word-count pairs in the same domain, 142 arXiv and 182 Wikipedia. Total 648 passages. Selected without replacement with seed 42 and kept in source order. `python -m src.data.build_unseen_test --match-only data/cleaned/test_unseen.jsonl --out <path>` reproduces it byte for byte. Evaluation pending. |
| `data/processed/claude_test_prompts.jsonl` | 1,000 original writing prompts for the Opus 5.5 frontier test |
| `data/generated/frontier/claude/texts.jsonl` | Raw Opus 5.5 responses, 999 unique, nonempty rows. `arxiv-1505.01105` (foot-and-mouth disease virus title) is blocked by Opus 5.5 safeguards on every attempt. `arxiv-1505.07494` originally held a refusal and was regenerated. A backup of the file before regeneration is in `/tmp/claude_texts_backup.jsonl`. 31 Wikipedia passages use `**bold**` titles. They are kept as generated, matching the Gemma and gpt-oss policy. |
| `data/cleaned/test_unseen_claude.jsonl` | Unseen Claude test. Built by `python -m src.data.build_unseen_test --generator claude --generated data/generated/frontier/claude/texts.jsonl`. Same human rows and order as `test_unseen.jsonl` with gpt-oss passages replaced by Claude ones. The human row for `arxiv-1505.01105` is dropped so pairs stay balanced. 999 human and 999 AI (arXiv 499/499, Wikipedia 500/500). Evaluation pending. |
| `data/cleaned/test_unseen_claude_length_matched.jsonl` | 138 exact word-count pairs, 58 arXiv and 80 Wikipedia. Total 276 passages. Same method as the gpt-oss file. Claude passages are longer (median about 260 words versus about 150 human), so fewer pairs match. Evaluation pending. |

## Next steps

Data and code are ready. No evaluation has been run on the files below. The user submits official GPU jobs.

1. Score the 1.7B LoRA checkpoint on the three pending unseen sets, one run each, and record the results in Section 12.
   `python -B -u -m src.eval.eval_qwen3 --checkpoint checkpoints/qwen3-1.7b-lora/best --data <file> --split test_unseen`
   with `<file>` set to `data/cleaned/test_unseen_gpt_oss_length_matched.jsonl`, `data/cleaned/test_unseen_claude.jsonl`, and `data/cleaned/test_unseen_claude_length_matched.jsonl`. The result header names the generator automatically.
2. Score the Fast-DetectGPT baseline on the Claude sets. `--test-unseen` now accepts several files and reuses the validation threshold for each:
   `python -B -u -m src.eval.eval_fast_detectgpt --size 1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --val data/cleaned/val.jsonl --test-unseen data/cleaned/test_unseen_claude.jsonl data/cleaned/test_unseen_claude_length_matched.jsonl --max-length 512 --batch-size 2`
3. Optionally score `data/cleaned/test_seen.jsonl` for both detectors. It has not been evaluated yet.
4. Use the length-matched and Claude results to decide how informative the BF16 LoRA size comparison will be at 8B, 14B, and 32B. DoRA is now available through `python -m src.train_qwen3 ... --adapter dora`. It uses the same rank 8, alpha 16, and `q_proj`/`v_proj` targets as LoRA, and `run.json` records `adapter`. Older runs without that field resume as LoRA. DoRA adds per-column magnitude weights and extra compute, so profile 32B memory with a short run before the official job. 32B memory profiling is still pending.

## Working agreements

- Keep generation outputs, cleaned datasets, and prompt manifests local. Remove temporary test artifacts after verification.
- Keep official metrics in Section 12. Use this handoff for live status, file locations, and the next concrete task.
