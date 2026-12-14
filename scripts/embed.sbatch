#!/bin/bash
#SBATCH --account=dw87
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=cs674-embed
#SBATCH --output=logs/embed-%j.log

# Save last-token representations for a fixed passage sample, one file per detector.
#   sbatch scripts/embed.sbatch qwen3-1.7b-lora-e1 qwen3-1.7b-lora-e1-plus-kimi
# Arguments are checkpoint directory names under checkpoints/. Submit from the project root.
set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python_bin="${EMBED_PYTHON:-/home/chen1226/.conda/envs/cs674-gen/bin/python}"
echo "Job: ${SLURM_JOB_ID} | node: ${SLURMD_NODENAME:-unknown} | started: $(date '+%F %T')"
"${python_bin}" -B -u -m src.eval.extract_embeddings --runs "$@"
echo "Finished: $(date '+%F %T')"
