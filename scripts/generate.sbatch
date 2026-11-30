#!/bin/bash
#SBATCH --job-name=cs674-phi-pilot
#SBATCH --account=dw87
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/generate-%j.log

# Prefer the model-aware wrapper (creates logs/ and selects resources):
#   bash scripts/submit_generation.sh phi
# Direct Phi submission from the project root after creating logs/:
#   mkdir -p logs
#   sbatch scripts/generate.sbatch
# Default: 20-title Phi pilot. Override with complete generate.py arguments:
#   sbatch scripts/generate.sbatch --model phi --limit 100 --preview-chars 0
# Requests above are Phi defaults; the wrapper overrides them before allocation.
set -euo pipefail
# Slurm starts in --chdir (set by the wrapper), or the submission directory.
# Respect that directory; SLURM_SUBMIT_DIR may be elsewhere when using --chdir.

# GPU nodes have no internet. Download checkpoints on a network-enabled node
# before submitting; read only the shared Hugging Face cache inside this job.
# Set these before Python imports transformers/huggingface_hub.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
# BF16 unpacking of gpt-oss can otherwise leave large fragmented allocations.
# Respect an explicit allocator setting from the submitting environment.
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

if [[ ! -f src/data/generate.py ]]; then
    echo "Submit from the project root containing src/data/generate.py." >&2
    exit 1
fi

# An absolute environment Python works without interactive conda activation.
generation_python="${GENERATION_PYTHON:-/home/chen1226/.conda/envs/cs674-gen/bin/python}"
if [[ $# -eq 0 ]]; then
    set -- --model phi --limit 20 --preview-chars -1
fi

echo "Job: ${SLURM_JOB_ID} | node: ${SLURMD_NODENAME:-unknown}"
echo "Project: ${PWD}"
echo "Python: ${generation_python}"
echo "Hugging Face: offline mode (cached files only)"
echo "PyTorch allocator: ${PYTORCH_ALLOC_CONF}"
"${generation_python}" -u - <<'PY'
import torch
import transformers
try:
    import accelerate
except ImportError:
    raise SystemExit(
        "Missing accelerate. Before resubmitting, run:\n"
        "conda activate cs674-gen\npython -m pip install accelerate"
    )
print(f"torch={torch.__version__} transformers={transformers.__version__} accelerate={accelerate.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU is visible inside this job.")
for index in range(torch.cuda.device_count()):
    print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
PY

exec "${generation_python}" -u src/data/generate.py "$@"
