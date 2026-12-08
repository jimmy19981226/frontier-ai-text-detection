#!/bin/bash
#SBATCH --account=dw87
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8

# Submit through the wrapper, which sets the job name, RAM, time, and log path:
#   bash scripts/submit_training.sh 8B
# Arguments are passed unchanged to python -m src.train_qwen3.
set -euo pipefail

# GPU nodes have no internet; read only the shared Hugging Face cache.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

if [[ ! -f src/train_qwen3.py ]]; then
    echo "Submit from the project root containing src/train_qwen3.py." >&2
    exit 1
fi
python_bin="${TRAIN_PYTHON:-/home/chen1226/.conda/envs/cs674-gen/bin/python}"

echo "Job: ${SLURM_JOB_ID} | node: ${SLURMD_NODENAME:-unknown} | started: $(date '+%F %T')"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
echo "Command: ${python_bin} -B -u -m src.train_qwen3 $*"
"${python_bin}" -B -u -m src.train_qwen3 "$@"
echo "Finished: $(date '+%F %T')"
