# Pipeline guide: reproducing every step

Detecting AI-generated academic and encyclopedia writing, including text from
generators held out of detector training.

Run the following commands from the project root. The Slurm scripts use the
account, QoS, and partition of the original cluster (`dw87`, `dw`); change them
for your own cluster.

## Split the human texts

```bash
python src/data/make_split.py
```

This creates `data/processed/human_split.jsonl`: 8,000 training, 1,000 validation,
and 1,000 test records. AI counterparts inherit each title's split.

## Generate AI counterparts

First prepare brief Wikipedia subject hints from the existing human introductions:

```bash
python src/data/prepare_subject_hints.py
```

This uses local text extraction, with no model or network calls, and creates
`data/processed/wikipedia_subjects.jsonl`. Each row contains the record ID,
title, a short definition excerpt, extraction method, review flags, review
status, and a hash of the source text. Inspect flagged cases and a sample of
other hints; a grammatical definition alone does not prove a good subject hint.
Edit `subject` to clarify an excerpt using the human source, set `reviewed` to
`true`, and clear `review_flags` after resolving them. The seven Wikipedia hints
in the original 20-title pilot were reviewed against their source texts. The
preparation script refuses to replace an existing hint
file unless `--overwrite` is explicitly supplied; that option replaces manual
edits too.

Prompt version 1 gives Wikipedia generators the title plus this short hint,
never the full human introduction. For example, “Nedenia” is identified as a
moth genus, rather than leaving the model to infer the subject from its name.
arXiv prompts remain title-based. All five generators read the same frozen
hint file. IDs, splits, sampling settings, and per-title seeds are unchanged.
Describe the Wikipedia experiment in the report as generation from **titles
and source-derived subject hints**. Because hints are excerpts or summaries
of human text, they can introduce some phrase overlap; inspect this during EDA.

Activate your model environment, with a CUDA-compatible PyTorch installation,
Transformers, and Accelerate. Recent Transformers is needed for the newer models:

```bash
python -m pip install -U transformers accelerate
```

Model-specific dependencies and GPU memory requirements still apply. Hugging Face
credentials and license acceptance are required for gated checkpoints such as
Llama. The script uses `device_map="auto"` across GPUs visible to the job; request
the appropriate GPU allocation before starting a real generation run. It does
not launch Slurm jobs or download weights during a dry run.

Preview prompts without loading a model or writing outputs:

```bash
python src/data/generate.py --model phi --limit 20 --dry-run
```

Run a 20-title pilot inside your GPU allocation:

```bash
python src/data/generate.py --model phi --limit 20
```

Alternatively, submit a Slurm batch job through the model-aware wrapper. It uses
the `cs674-gen` environment and account/QoS `dw87` on partition `dw`. Ensure
dependencies are installed in that environment before submitting:

```bash
conda activate cs674-gen
python -m pip install accelerate
bash scripts/submit_generation.sh phi --dry-run
bash scripts/submit_generation.sh phi
```

The wrapper defaults to a 20-title pilot with full answers in the log. It sets
the model, job name, and resource requests before Slurm allocates the job, and
creates `logs/` automatically. `--dry-run` only prints the submission command.
Use another alias to select a different model:

```bash
bash scripts/submit_generation.sh llama
bash scripts/submit_generation.sh olmo --limit 50
bash scripts/submit_generation.sh gemma --full
```

| Model | A100 GPUs | Host RAM | CPUs | Pilot time limit | Full-run time limit |
|---|---:|---:|---:|---|---|
| phi | 1 | 64 GB | 4 | 1 hour | 48 hours |
| gemma | 1 | 128 GB | 8 | 2 hours | 72 hours |
| olmo | 1 | 160 GB | 8 | 2 hours | 72 hours |
| llama | 2 | 256 GB | 8 | 2 hours | 72 hours |
| gpt-oss | 4 | 512 GB | 16 | 3 hours | 72 hours |

These are initial estimates based on cached weights and batch-size-one
generation. All five model paths have been checked with 20-title pilots on the
listed GPU allocations. Gemma turn-marker cleanup and both gpt-oss channel
formats are handled; the corrected gpt-oss saving pipeline was additionally
verified by replaying its retained raw outputs. Verification logs and pilot
datasets were deleted after inspection; official dataset files are preserved.
Slurm memory requests are host RAM,
separate from the GPUs' memory. Full runs may need resubmission to finish;
completed records are skipped. The `dw87` wall-time maximum is 72 hours.
The gpt-oss preset allows BF16 fallback because the current environment lacks
the `kernels` package and cached MXFP4 Triton kernels. Native MXFP4 support can
reduce the GPU requirement once installed, cached, and verified; see the
[Transformers MXFP4 documentation](https://huggingface.co/docs/transformers/en/quantization/mxfp4).
For gpt-oss, weight placement is balanced across visible GPUs with an 85%
per-GPU memory budget, leaving room for loading buffers and inference. The
batch script defaults `PYTORCH_ALLOC_CONF` to `expandable_segments:True`, while
respecting an existing allocator setting. This addresses fragmentation seen in
a full-run load after the pilot had passed. Placement budgets guide the loader;
they are not hard caps on all CUDA allocations. See
[PyTorch CUDA memory management](https://docs.pytorch.org/docs/2.14/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf).

Override resources before `--`, and put `generate.py` options after `--`:

```bash
bash scripts/submit_generation.sh llama --gpus 2 --mem 256G --time 03:00:00 -- --source wikipedia
```

`--full` removes the 20-title limit and hides text previews to keep logs smaller;
it does not change temperature, top-p, word limits, or the token budget. These
generation settings retain their common defaults across models. `--full` and
`--limit` cannot be combined. Override previews with e.g. `-- --preview-chars 200`.

Monitor the returned job ID using `squeue -j JOB_ID` and
`tail -f logs/generate-JOB_ID.log`. Logs remain after completion, and the job
continues after you disconnect. The wrapper works from any directory and uses
the project root as the job's working directory.

`scripts/generate.sbatch` remains the execution script. Its direct submission
defaults still describe the Phi pilot, so prefer the wrapper for other models.

GPU nodes have no internet. The batch script sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` before starting Python, so tokenizer and model loading
use only the shared local cache. Download each model from a network-enabled
node before submitting it, using the same environment/cache location:

```bash
conda activate cs674-gen
hf download microsoft/phi-4
```

Phi's tokenizer and all six weight shards have already been cached. Other
models must be downloaded separately (with Hugging Face authentication/license
acceptance where required). Missing cached files cause an offline error rather
than repeated attempts to reach the Hub. See the
[Hugging Face offline-mode documentation](https://huggingface.co/docs/transformers/en/installation#offline-mode).

After inspecting the pilot, generate the rest with the same settings:

```bash
python src/data/generate.py --model phi
```

Other aliases are `llama`, `gemma`, `olmo`, and `gpt-oss`. Run one model per job.
The default output is `data/generated/<model>/texts.jsonl`, containing only
outputs from the current prompt design (version 1). `prompt_version` remains
in the metadata to identify the prompt used, and resume rejects incompatible
settings. `--subject-hints` selects another hint file. The full input's
Wikipedia records must each have a hint with a matching title and source-text
hash, even when `--source` or `--limit` selects a smaller subset. The manifest's
SHA-256 hash is recorded in generation settings; modifying it requires a new
output file rather than mixing different hints during resume.

The terminal shows run settings, model loading time, the current title and split,
a working spinner, saved-title progress, elapsed time, estimated time remaining,
average generated tokens per second, quality flags, and a wrapped preview of
each final answer after it is saved. ETA and speed cover the current generation
session, excluding model loading. With redirected output (e.g. a Slurm log),
the spinner becomes a plain status line every 30 seconds. Messages are flushed
immediately. Text previews appear after each answer finishes, rather than token
by token.

Use `--preview-chars -1` to display full answers or `--preview-chars 0` to hide
them. The default preview is 600 characters. These display settings do not affect
generated text or resume compatibility:

```bash
python src/data/generate.py --model phi --limit 20 --preview-chars -1
```

- arXiv prompts use titles; Wikipedia prompts also use brief source-derived
  subject hints. The full human passage is never sent to the generator.
- Defaults: temperature 0.8, top-p 0.95, top-k disabled, 100–300 requested words,
  and a 1,024-token generation budget. Token and word limits are different.
- Gemma thinking is disabled through its chat template. gpt-oss uses low reasoning
  effort; only its final channel becomes `text`. Its reasoning may require a
  larger `--max-new-tokens` budget; inspect the pilot before the full run.
- Each row contains `human_id`, title, source, subject hint/review status, split, generator, final `text`,
  `raw_text`, word count, prompt, settings, per-title seed, and resolved model
  revision when available. Raw outputs are retained for later cleaning/auditing.
- `quality_flags` identifies empty final answers, word-count violations, and
  possible token truncation. Review these before building detector datasets.
  The script does not truncate prose to a word count or silently resample failures.
- Each row is flushed and synced immediately. Rerunning skips completed IDs;
  `--limit` caps the selected titles before this check. Removing it extends a pilot.
  Changed settings or saved title/split assignments are rejected. Use `--revision`
  with a Hugging Face commit hash to pin a checkpoint.
- Use a different `--out` when changing settings. If a hard interruption leaves
  a partial JSON line, the script reports its location for inspection rather than
  deleting saved data. Run only one process per output file.
- `--source arxiv` or `--source wikipedia` restricts the domain; `--split test`
  restricts the title split. `--model-id` can select a local model checkpoint.

**gpt-oss is held out:** its outputs must never enter detector training or
validation, even if the title's `split` says `train` or `val`. The full project
plan generates all 10,000 titles per model; only the 1,000 test-title gpt-oss
outputs are used in the main unseen-generator evaluation. To generate only that
subset, add `--split test`.

The model-specific loading and output handling follow the
[Gemma model card](https://huggingface.co/google/gemma-4-31B-it) and
[gpt-oss model card](https://huggingface.co/openai/gpt-oss-120b).

## Load the Qwen3 detector

`src/models/qwen3.py` loads a pretrained Qwen3 decoder with a new two-class
classification head. Supported sizes are `1.7B`, `8B`, `14B`, and `32B`;
labels are **0 = human** and **1 = AI**.

Download the selected checkpoint from a network-enabled node first:

```bash
conda activate cs674-gen
hf download Qwen/Qwen3-1.7B
```

Then import the loader from the project root:

```python
from src.models.qwen3 import load_qwen3

model, tokenizer = load_qwen3(size="1.7B")
```

The loader defaults to local files only and BF16 weights on CPU. Change `size`
to select another checkpoint; use `revision="COMMIT_HASH"` to pin its version.
Tokenize passage text directly, without a chat template, title, or metadata.
The model produces two logits per passage. Its newly initialized classifier
must be trained before predictions are meaningful; the initial missing-head
weight warning is expected.

For BF16 LoRA, install `peft` and call `load_qwen3(size="1.7B", use_lora=True)`.
This freezes the backbone and trains the query and value projection adapters
and the classification head when you run training. The caller handles GPU
placement and the training loop. Model and tokenizer behavior follow
the [Transformers Qwen3 documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3#transformers.Qwen3ForSequenceClassification).

## Train the detector

Run the trainer from the project root in `cs674-gen` on a single allocated
BF16-capable GPU. Cache the selected Qwen3 checkpoint on the login node first.
Supply two cleaned JSONL files, one for each split. Each record needs `text`,
`title`, `split` (`train` or `val`), and integer `label` (0 human, 1 AI).
AI records also need `generator` set to `phi`, `llama`, `gemma`, or `olmo`.
Only passage text goes to the tokenizer. Titles and generator names guard
against split leakage and accidental inclusion of the held-out generator.

```bash
python -u -m src.train_qwen3 --size 1.7B \
  --train path/to/cleaned/train.jsonl --val path/to/cleaned/val.jsonl \
  --out checkpoints/qwen3-1.7b-lora
```

The pilot defaults use unweighted cross-entropy, three epochs, a microbatch
of two, eight accumulation steps, and a 512-token limit. Use `--help` for
overrides. Set `--log-steps 1` to print every optimizer step. Validation runs
after each epoch and reports loss, accuracy, macro-F1, AI-class F1, and the fraction
of human passages labeled AI. The highest validation macro-F1 selects the adapter
and classifier exported to `best/`. To resume from the last epoch checkpoint,
repeat the command with the same input files and settings and add `--resume`.

For live loss curves in a browser, install `tensorboard` in `cs674-gen` on
the login node and add `--tensorboard` to the training command. TensorBoard
reads event files from the training output directory. Training loss updates
at each logging step, and validation loss updates after each epoch.

Open an SSH session that forwards port 6006 from your computer:

```bash
ssh -L 6006:127.0.0.1:6006 <user>@<login-host>
```

Inside that session, start TensorBoard from the project root:

```bash
conda activate cs674-gen
tensorboard --logdir checkpoints/qwen3-1.7b-lora --host 127.0.0.1 --port 6006
```

Open http://localhost:6006/ on your computer and select `train/loss` or
`eval/loss` under Scalars.
