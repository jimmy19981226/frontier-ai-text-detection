#!/bin/bash
#SBATCH --account=dw87
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=32
#SBATCH --mem=400G
#SBATCH --exclusive
#SBATCH --job-name=cs674-gen-kimi
#SBATCH --output=logs/gen-kimi-%j.log

# Kimi K2.6 (595 GB INT4) needs all 8 A100 80 GB GPUs of one node.
#   Pilot (2 passages):  sbatch --time=02:00:00 scripts/generate_kimi.sbatch --pilot
#   Full run (9,000):    sbatch --time=12:00:00 scripts/generate_kimi.sbatch
#   Extra samples:       sbatch --time=16:00:00 scripts/generate_kimi.sbatch --samples 2 3 4
# Arguments are passed to python -m src.data.generate_kimi. Submit from the project root.
set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
python_bin="${GEN_PYTHON:-/home/chen1226/.conda/envs/cs674-gen/bin/python}"

echo "Job: ${SLURM_JOB_ID} | node: ${SLURMD_NODENAME:-unknown} | started: $(date '+%F %T')"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown) | GPUs: $(nvidia-smi -L | wc -l)"
"${python_bin}" -B -u -m src.data.generate_kimi "$@"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
echo "Finished: $(date '+%F %T')"
