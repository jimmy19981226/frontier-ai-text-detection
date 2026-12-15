# To Catch a Frontier Model, Train on One: Detecting Claude-Written Text

Fine-tuned Qwen3 detectors (1.7B to 32B, LoRA/DoRA) reach **near-perfect accuracy on the AI generators they were trained on, yet miss roughly half of the text written by a frontier model (Claude Opus 5.5)**. This project builds a 54,000-passage benchmark, diagnoses why that happens, and shows that **training on a frontier-level generator (Kimi K2.6) instead of weaker open models raises Claude detection from 0.77 to 0.96 macro-F1** at the same data size. The gain repeats on a second, harder frontier model from another company (GPT-6.2 Sol): Kimi-trained detectors rank Sol text far better (AUROC 0.96 vs 0.82).

> All experiments were run on an A100 Slurm cluster; every number below is recomputed from saved per-passage predictions, and the training-data experiments use three seeds each.

## Highlights

| | Claude macro-F1 (3 seeds) | Claude AUROC | Claude recall |
|---|---|---|---|
| Baseline: trained on 4 open generators (Llama, Gemma, OLMo, Phi) | 0.766 ± 0.132 | 0.975 | 56.7% |
| Same recipe, gpt-oss-120b as the only AI writer | 0.797 ± 0.038 | 0.983 | 61.0% |
| Same recipe, **Kimi K2.6** as the only AI writer | 0.932 ± 0.022 | 0.996 | 86.5% |
| **Kimi K2.6, 4 passages per title** (same size as baseline) | **0.961 ± 0.018** | **0.996** | **92.3%** |

- **Bigger detectors do not help.** With three seeds each, 1.7B, 8B, and 32B LoRA detectors are all near-perfect on their training generators, but Claude macro-F1 stays within seed noise (0.766, 0.811, 0.801), and 32B ranks Claude worse (AUROC 0.941 vs 0.975 at 1.7B).
- **The training generator matters more than the amount of data.** At identical size, titles, and class ratio, swapping four weak generators for one frontier model lifts Claude F1 by 0.20, and every Kimi seed beats every baseline seed. No human false-positive rate rises above 0.3%.
- **Much of the gap is a misplaced decision threshold.** A deployable cut-off chosen only from human validation text (1% false alarms, no Claude data) raises the baseline from 0.766 to 0.915; Kimi-trained detectors still lead at every cut-off.
- **A loss-side fix is no substitute for better data.** Label smoothing (0.1) on the baseline data lowers Claude macro-F1 to 0.721 ± 0.062 and AUROC to 0.941 (every seed below every unsmoothed seed on AUROC), while Kimi data raises both.
- **It is not a vocabulary shortcut.** Kimi uses as many stereotyped "AI words" as gpt-oss, and a word-count detector finds Kimi easier than Claude, yet Kimi training transfers to Claude far better.
- **The gain holds for a second frontier model.** GPT-6.2 Sol uses fewer stereotyped AI words than the human writers, so every detector misses most of it at the default threshold (Kimi ×4: 28.7% recall, baseline: 9.8%). Kimi-trained detectors still rank Sol far better (AUROC 0.961 vs 0.822; every Kimi seed above every baseline seed), and with the validation-only cut-off they reach 0.83 macro-F1 versus 0.58. Larger detectors do worse (32B AUROC 0.775).
- **Single runs are unreliable.** The baseline's Claude F1 ranges from 0.62 to 0.88 across seeds while every seed is perfect on seen generators (underspecification), so all comparisons use three seeds.

## Results

**Training data, 3 seeds each.** Left: the detector as trained. Right: the best possible single cut-off, an upper bound that uses Claude labels.

![Claude macro-F1 by training setup and seed](docs/figures/fig_claude_f1_by_seed.png)

**Detector size (three seeds for 1.7B, 8B, and 32B LoRA).** Larger models fit the training generators equally well, but Claude macro-F1 does not improve with size and 32B ranks Claude worse.

![Detector size comparison](docs/figures/fig_size_comparison.png)

**Inside the detectors.** Last-token hidden states of 1,496 fixed passages, projected onto each detector's decision direction (x) and the largest remaining variation (y). Human and typical AI text form two tight clouds; Claude (pink) spreads along the path between them, and Kimi-trained detectors pull it across the threshold.

![Embedding maps](docs/figures/fig_embedding_maps.png)

## Data

Human text is half arXiv abstracts (pre-2020) and half Wikipedia introductions. Each AI passage is written from the **same title** as its human counterpart, so every pair shares a topic and splits never leak titles.

| Split | Human | AI | AI writers |
|---|---|---|---|
| Train | 8,000 | 31,983 | Llama 3.3 70B, Gemma 4 31B, OLMo 3.1 32B, Phi-4 |
| Validation | 1,000 | 3,998 | same four |
| Seen test | 1,000 | 3,998 | same four |
| Unseen generator test | 1,000 | 1,000 | gpt-oss-120b |
| Unseen frontier test | 999 | 999 | Claude Opus 5.5 |
| Second unseen frontier test | 999 (same as Claude) | 999 | GPT-6.2 Sol, same titles as the Claude test |
| Length-matched subsets | 324 + 138 + 471 pairs | | gpt-oss, Claude, Sol |

Frontier training data: 8,983 titles × 4 samples from **Kimi K2.6** (1T-parameter MoE, INT4), served with vLLM on an 8 × A100 node.

## Method

- **Detector:** `Qwen3ForSequenceClassification` with BF16 LoRA (rank 8, alpha 16, `q_proj`/`v_proj`) plus a trainable score head; 1 epoch, AdamW, learning rate 2e-4 with linear decay, effective batch 16, 512 tokens, best checkpoint by validation macro-F1. DoRA is compared at 32B.
- **Baseline:** Fast-DetectGPT with frozen Qwen3-1.7B (zero-shot); it fails on Claude (AUROC 0.25).
- **Experiments:**
  - a size comparison: 1.7B, 8B, and 32B LoRA × three seeds; 14B LoRA and 32B DoRA × one seed
  - six training-data setups × three seeds (18 runs): baseline, + gpt-oss, + Kimi, gpt-oss only, Kimi only, and Kimi only ×4
  - a label-smoothing control: baseline data with smoothing 0.1 × three seeds
- **Analysis:**
  - a threshold check (default, Claude-tuned upper bound, and a fair validation-only cut-off over 100 stratified splits)
  - embedding maps from a forward hook on the score layer
  - text statistics and a naive Bayes detector to rule out vocabulary shortcuts

## Repository layout

```
src/
  data/      collect arXiv and Wikipedia, split, generate AI text (5 open models, Claude, Kimi via vLLM;
             a partial GPT-6.2 run that no result uses), build length-matched and extra-generator sets
  models/    Qwen3 sequence-classifier loading
  train_qwen3.py          LoRA/DoRA training (Hugging Face Trainer, seeds, TensorBoard)
  eval/      eval_qwen3.py, eval_fast_detectgpt.py, threshold_check.py,
             extract_embeddings.py, plot_embeddings.py
  eval/summarize_results.py   collects every run's test metrics into results/
scripts/     Slurm submit wrappers and batch files (training, evaluation, generation, embeddings)
results/     detector_metrics.csv: macro-F1, AUROC, AI recall, and human false-positive rate
             for every trained run on every test set
data/        human source passages and the fixed title split (AI-generated text is not committed)
docs/        PIPELINE.md (step-by-step reproduction guide), README figures, time-log.xlsx (hours by category)
requirements.txt            package versions used for the reported runs
```

## Reproduce

The full step-by-step guide is in [docs/PIPELINE.md](docs/PIPELINE.md). In short:

```bash
python -m pip install -r requirements.txt                     # Python 3.11, BF16-capable GPU
python src/data/make_split.py                                  # 8k/1k/1k title split
bash scripts/submit_generation.sh phi                          # generate AI counterparts (per model)
python -m src.data.build_extra_train kimi4 --only             # human + Kimi x4 training data
bash scripts/submit_training.sh 1.7B --only-generator kimi4 --seed 42
bash scripts/submit_eval.sh checkpoints/qwen3-1.7b-lora-e1-only-kimi4 --after <train-job-id>
python -m src.eval.threshold_check                             # cut-off analysis
sbatch scripts/embed.sbatch qwen3-1.7b-lora-e1-only-kimi4      # embedding maps
python -m src.eval.summarize_results                           # results/detector_metrics.csv
```

Generated datasets, checkpoints, and logs are not committed because of size; per-run metrics are in
[results/detector_metrics.csv](results/detector_metrics.csv).

## Data sources and licenses

- **Wikipedia** introductions (`data/human/wikipedia.jsonl`) are from the May 1, 2020 [Wikipedia](https://en.wikipedia.org/) dump, licensed under
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). This text, including its copies in `data/processed/`, keeps that license; record IDs identify each source article.
- **arXiv** abstracts (`data/human/arxiv.jsonl`) come from the Cornell arXiv metadata snapshot, released under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) by [arXiv](https://arxiv.org/).
- AI-generated passages were produced with each model under its own license and terms of use and are not committed.
- The code is released under the MIT License (see [LICENSE](LICENSE)).

## Tech stack

PyTorch · Hugging Face Transformers / PEFT (LoRA, DoRA) · vLLM (tensor-parallel serving of a 1T-parameter MoE) · Slurm on A100 GPUs · NumPy · Matplotlib

## Limitations

- The size comparison has three seeds for 1.7B, 8B, and 32B LoRA but one seed for 14B and 32B DoRA; seed variance on Claude is large at every size.
- The frontier training data comes from one model (Kimi K2.6); the frontier test sets come from two (Claude Opus 5.5 and GPT-6.2 Sol).
- Frontier-model text (Claude, GPT-6.2) was used only for evaluation and is not redistributed.
- The Claude-tuned threshold is an upper bound; the validation-only threshold is the deployable result.
