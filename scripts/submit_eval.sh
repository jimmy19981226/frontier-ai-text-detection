#!/bin/bash
# Submit eval.sbatch for a finished run, with resources chosen from run.json.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/submit_eval.sh RUN_DIR [--after TRAIN_JOB_ID] [--data FILE ...] [--time TIME] [--mem SIZE] [--dry-run]

Scores RUN_DIR/best on validation, the seen test, the full and length-matched
gpt-oss tests, the full and length-matched Claude tests, and the Sol tests when
they exist. All results go to logs/eval-<run name>-<job id>.log.
--data FILE (repeatable) scores only those unseen-test files, e.g. a newly added
generator, keeping earlier predictions untouched.

Example:
  bash scripts/submit_eval.sh checkpoints/qwen3-8b-lora-e1
EOF
}
die() { echo "Error: $*" >&2; exit 2; }

if [[ $# -eq 0 ]]; then usage >&2; exit 2; fi
if [[ $1 == -h || $1 == --help ]]; then usage; exit 0; fi
run_dir=${1%/}
shift
after=""
if [[ ${1:-} == --after ]]; then
    [[ -n ${2:-} ]] || die "--after requires a job ID"; after=$2; shift 2
fi
if [[ -n $after ]]; then
    # The training job has not finished yet: take the size from the run name.
    size=$(basename "$run_dir" | sed -n 's/^qwen3-\([0-9.]*[bB]\)-.*/\1/p' | tr b B)
else
    [[ -f "$run_dir/run.json" && -d "$run_dir/best" ]] || die "$run_dir needs run.json and best/"
    size=$(sed -n 's/.*"size": *"\([^"]*\)".*/\1/p' "$run_dir/run.json")
fi

# About 15,000 passages in total; 1.7B scores about 54 passages/s.
case "$size" in
    1.7B) memory=64G;  wall_time=01:00:00 ;;
    8B)   memory=96G;  wall_time=02:00:00 ;;
    14B)  memory=128G; wall_time=03:00:00 ;;
    32B)  memory=192G; wall_time=06:00:00 ;;
    *) die "unknown size '$size' in $run_dir/run.json" ;;
esac
dry_run=false
data_files=()
time_set=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --time) [[ -n ${2:-} ]] || die "--time requires a value"; wall_time=$2; time_set=true; shift 2 ;;
        --mem) [[ -n ${2:-} ]] || die "--mem requires a value"; memory=$2; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        --data) [[ -n ${2:-} ]] || die "--data requires a file"; data_files+=("$2"); shift 2 ;;
        *) die "unknown option '$1'" ;;
    esac
done

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
name=$(basename "$run_dir")
command=(
    sbatch "--job-name=cs674-eval-${name}" "--mem=${memory}" "--time=${wall_time}"
    ${after:+"--dependency=afterok:${after}"}
    "--chdir=${project_root}" "--output=${project_root}/logs/eval-${name}-%j.log"
    "${script_dir}/eval.sbatch" "$run_dir" ${data_files[@]+"${data_files[@]}"}
)
for f in ${data_files[@]+"${data_files[@]}"}; do [[ -f "$project_root/$f" ]] || die "$f not found"; done
if [[ ${#data_files[@]} -gt 0 ]] && ! $time_set; then
    # A few thousand passages instead of about 15,000.
    case "$size" in 1.7B|8B) wall_time=00:30:00 ;; *) wall_time=01:30:00 ;; esac
fi
printf 'Evaluate %s (Qwen3-%s) | host RAM: %s | time: %s\n' "$run_dir" "$size" "$memory" "$wall_time"
printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'
if $dry_run; then echo "Dry run only: no job submitted."; exit 0; fi
mkdir -p -- "${project_root}/logs"
exec "${command[@]}"
