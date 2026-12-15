#!/bin/bash
#SBATCH --account=dw87
#SBATCH --partition=dw
#SBATCH --qos=dw87
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8

# Submit through the wrapper:  bash scripts/submit_eval.sh checkpoints/qwen3-8b-lora-e1
# Scores RUN_DIR/best on every official evaluation file, one after another, and
# saves one prediction per passage to RUN_DIR/predictions/<file name>.
set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

run_dir=${1:?usage: eval.sbatch RUN_DIR [UNSEEN_TEST.jsonl ...]}
shift
python_bin="${EVAL_PYTHON:-${HOME}/.conda/envs/cs674-gen/bin/python}"
echo "Job: ${SLURM_JOB_ID} | node: ${SLURMD_NODENAME:-unknown} | started: $(date '+%F %T')"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown) | checkpoint: ${run_dir}/best"

evaluations=(
    "val data/cleaned/val.jsonl"
    "test_seen data/cleaned/test_seen.jsonl"
    "test_unseen data/cleaned/test_unseen.jsonl"
    "test_unseen data/cleaned/test_unseen_gpt_oss_length_matched.jsonl"
    "test_unseen data/cleaned/test_unseen_claude.jsonl"
    "test_unseen data/cleaned/test_unseen_claude_length_matched.jsonl"
)
for extra in data/cleaned/test_unseen_sol.jsonl data/cleaned/test_unseen_sol_length_matched.jsonl; do
    [[ -f $extra ]] && evaluations+=("test_unseen $extra")
done
# Optional: score only the given unseen-test files (e.g. a newly added generator).
if [[ $# -gt 0 ]]; then
    evaluations=()
    for data in "$@"; do evaluations+=("test_unseen $data"); done
fi
failed=0
for item in "${evaluations[@]}"; do
    read -r split data <<<"$item"
    echo
    echo "================ ${data} ================"
    if ! "${python_bin}" -B -u -m src.eval.eval_qwen3 --checkpoint "${run_dir}/best" --data "$data" --split "$split" \
            --save-predictions "${run_dir}/predictions/$(basename "$data")"; then
        echo "FAILED | ${data}" >&2
        failed=1
    fi
done
echo "Finished: $(date '+%F %T')"
exit $failed
