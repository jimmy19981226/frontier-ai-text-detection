# CS674 Final Project

Detecting AI-generated academic and encyclopedia writing, including text from
generators held out of detector training.

Run the following commands from the project root.

## Split the human texts

```bash
python src/data/make_split.py
```

This creates `data/processed/human_split.jsonl`: 8,000 training, 1,000 validation,
and 1,000 test records. AI counterparts inherit each title's split.

## Generate AI counterparts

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

Alternatively, submit the pilot as a Slurm batch job. The supplied script uses
the `cs674-gen` environment, account/QoS `dw87`, partition `dw`, one A100 GPU,
four CPUs, 64 GB host RAM, and a one-hour limit. Install missing dependencies in
the environment before submitting (the current environment needs `accelerate`):

```bash
conda activate cs674-gen
python -m pip install accelerate
mkdir -p logs
sbatch scripts/generate.sbatch
```

No arguments means a 20-title Phi pilot with full answers in the log. Pass
complete `generate.py` arguments after the script name to customize it. Monitor
the returned job ID using `squeue -j JOB_ID` and
`tail -f logs/generate-JOB_ID.log`. Logs remain available after the job ends, and
the job continues after you disconnect. Create `logs/` before submitting because
Slurm opens its log before the script starts. Adjust GPUs, RAM, and wall time
for larger models or full generation runs; pilot resources are not intended
for every generator.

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
The default output is `data/generated/<model>/texts.jsonl`.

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

- Prompts use only the title and source, never the original human text.
- Defaults: temperature 0.8, top-p 0.95, top-k disabled, 100–300 requested words,
  and a 1,024-token generation budget. Token and word limits are different.
- Gemma thinking is disabled through its chat template. gpt-oss uses low reasoning
  effort; only its final channel becomes `text`. Its reasoning may require a
  larger `--max-new-tokens` budget; inspect the pilot before the full run.
- Each row contains `human_id`, title, source, split, generator, final `text`,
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
