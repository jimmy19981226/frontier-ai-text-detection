#!/bin/bash
# Choose resources before Slurm starts generate.sbatch. No model is loaded here.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/submit_generation.sh MODEL [OPTIONS] [-- GENERATE_ARGS...]

Models: phi, gemma, olmo, llama, gpt-oss
Default: a 20-title pilot displaying full generated answers.

Options:
  --full             Generate all selected titles instead of a pilot
  --limit N          Pilot size (default: 20); cannot be combined with --full
  --gpus N           Override the number of A100 GPUs on one node
  --mem SIZE         Override host RAM, e.g. 128G
  --cpus N           Override CPUs per task
  --time TIME        Override Slurm wall time, e.g. 02:00:00 or 2-00:00:00
  --dry-run          Print the submission command without submitting a job
  -h, --help         Show this help

Arguments after -- are passed unchanged to generate.py. Specify --model and
--limit through this wrapper so the job name and resources match the task.

Examples:
  bash scripts/submit_generation.sh phi --dry-run
  bash scripts/submit_generation.sh llama
  bash scripts/submit_generation.sh gemma --full
  bash scripts/submit_generation.sh olmo --time 03:00:00 -- --source wikipedia
  bash scripts/submit_generation.sh phi --limit 50 -- --preview-chars 200
EOF
}

die() { echo "Error: $*" >&2; exit 2; }
need_value() {
    if [[ $# -lt 2 ]]; then die "$1 requires a value"; fi
    if [[ -z $2 ]]; then die "$1 requires a nonempty value"; fi
}
positive_integer() { [[ $1 =~ ^[1-9][0-9]*$ ]]; }

if [[ $# -eq 0 ]]; then usage >&2; exit 2; fi
if [[ $1 == -h || $1 == --help ]]; then usage; exit 0; fi
model=$1
shift

# Estimates for the cached checkpoints, auto dtype, batch size one, and 1,024
# new tokens. All five presets passed 20-title pilots; full runs still need
# monitoring. RAM is host RAM, separate from GPU memory.
case "$model" in
    phi)     gpus=1; memory=64G;  cpus=4;  pilot_time=01:00:00; full_time=2-00:00:00 ;;
    gemma)   gpus=1; memory=128G; cpus=8;  pilot_time=02:00:00; full_time=3-00:00:00 ;;
    olmo)    gpus=1; memory=160G; cpus=8;  pilot_time=02:00:00; full_time=3-00:00:00 ;;
    llama)   gpus=2; memory=256G; cpus=8;  pilot_time=02:00:00; full_time=3-00:00:00 ;;
    # kernels is not installed/cached in cs674-gen. Allow BF16 fallback rather
    # than assuming the 120B checkpoint will remain MXFP4 on an offline node.
    gpt-oss) gpus=4; memory=512G; cpus=16; pilot_time=03:00:00; full_time=3-00:00:00 ;;
    *) die "unknown model '$model'; choose phi, gemma, olmo, llama, or gpt-oss" ;;
esac

full=false
limit=20
limit_set=false
dry_run=false
wall_time=""
generate_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --full) full=true; shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        --limit|--gpus|--mem|--cpus|--time)
            need_value "$@"
            case "$1" in
                --limit) limit=$2; limit_set=true ;;
                --gpus) gpus=$2 ;;
                --mem) memory=$2 ;;
                --cpus) cpus=$2 ;;
                --time) wall_time=$2 ;;
            esac
            shift 2
            ;;
        --) shift; generate_args=("$@"); break ;;
        *) die "unknown option '$1'; put generate.py options after --" ;;
    esac
done

if $full && $limit_set; then die "--full and --limit cannot be combined"; fi
positive_integer "$gpus" || die "--gpus must be a positive integer"
positive_integer "$cpus" || die "--cpus must be a positive integer"
positive_integer "$limit" || die "--limit must be a positive integer"
[[ $memory =~ ^[1-9][0-9]*[KMGTkmgt]?$ ]] || die "invalid --mem; use e.g. 128G"
for arg in "${generate_args[@]}"; do
    case "$arg" in
        --model|--model=*|--limit|--limit=*)
            die "pass the model as the first argument and --limit before --" ;;
    esac
done

mode=pilot
preview=-1
if $full; then
    mode=full
    preview=0
    wall_time=${wall_time:-$full_time}
else
    wall_time=${wall_time:-$pilot_time}
fi
[[ $wall_time =~ ^([0-9]+-)?[0-9]+(:[0-5][0-9]){0,2}$ ]] || die "invalid --time format"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
command=(
    sbatch
    "--job-name=cs674-${model}-${mode}"
    --account=dw87 --partition=dw --qos=dw87 --nodes=1 --ntasks=1
    "--gres=gpu:a100:${gpus}" "--cpus-per-task=${cpus}"
    "--mem=${memory}" "--time=${wall_time}"
    "--chdir=${project_root}"
    "--output=${project_root}/logs/generate-%j.log"
    "${script_dir}/generate.sbatch"
    --model "$model"
)
if ! $full; then command+=(--limit "$limit"); fi
command+=(--preview-chars "$preview" "${generate_args[@]}")

printf 'Model: %s | mode: %s | A100 GPUs: %s | host RAM: %s | CPUs: %s | time: %s\n' \
    "$model" "$mode" "$gpus" "$memory" "$cpus" "$wall_time"
printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'
if $dry_run; then
    echo "Dry run only: no job submitted."
    exit 0
fi
mkdir -p -- "${project_root}/logs"
exec "${command[@]}"
