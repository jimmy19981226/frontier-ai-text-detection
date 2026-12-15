#!/bin/bash
# Choose resources before Slurm starts train.sbatch. No model is loaded here.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/submit_training.sh SIZE [OPTIONS] [-- TRAIN_ARGS...]

Sizes: 1.7B, 8B, 14B, 32B
Default: one epoch of BF16 LoRA on the official train/validation splits,
saved to checkpoints/qwen3-<size>-<adapter>-e<epochs>.

Options:
  --adapter TYPE     lora (default) or dora
  --epochs N         Training epochs (default: 1)
  --profile [N]      Short memory and speed check of N steps (default: 20);
                     saves nothing and writes to /tmp
  --extra-generator NAME
                     Train on data/cleaned/{train,val}_plus_NAME.jsonl (built by
                     python -m src.data.build_extra_train NAME); output gets -plus-NAME
  --only-generator NAME
                     Train on human + NAME only: data/cleaned/{train,val}_only_NAME.jsonl
                     (build_extra_train NAME --only); output gets -only-NAME
  --seed N           Training seed (default: 42); other seeds add -sN to the output name
  --label-smoothing X
                     Cross-entropy label smoothing, e.g. 0.1 (default: 0); output gets -lsX, e.g. -ls0.1
  --resume           Continue an interrupted run in the same output directory
  --no-tensorboard   Do not record TensorBoard curves (recorded by default in
                     <output>/tensorboard; view with tensorboard --logdir checkpoints)
  --mem SIZE         Override host RAM, e.g. 192G
  --time TIME        Override wall time, e.g. 12:00:00 or 2-00:00:00
  --dry-run          Print the submission command without submitting
  -h, --help         Show this help

Arguments after -- are passed unchanged to python -m src.train_qwen3, for
example -- --batch-size 1 --accumulation 16 (same effective batch of 16).

Examples:
  bash scripts/submit_training.sh 32B --profile
  bash scripts/submit_training.sh 32B --adapter dora --profile
  bash scripts/submit_training.sh 8B
  bash scripts/submit_training.sh 32B -- --batch-size 1 --accumulation 16
EOF
}

die() { echo "Error: $*" >&2; exit 2; }
need_value() { [[ $# -ge 2 && -n $2 ]] || die "$1 requires a value"; }

if [[ $# -eq 0 ]]; then usage >&2; exit 2; fi
if [[ $1 == -h || $1 == --help ]]; then usage; exit 0; fi
size=$1
shift

# Host RAM covers loading BF16 weights on CPU before moving them to the GPU.
# Times are for one epoch, scaled from the 1.7B run (about 1.1 h per epoch),
# with margin for validation. The dw87 QOS allows at most 3 days.
case "$size" in
    1.7B) memory=64G;  epoch_hours=3 ;;
    8B)   memory=96G;  epoch_hours=10 ;;
    14B)  memory=128G; epoch_hours=18 ;;
    32B)  memory=192G; epoch_hours=40 ;;
    *) die "unknown size '$size'; choose 1.7B, 8B, 14B, or 32B" ;;
esac

adapter=lora
epochs=1
profile=0
resume=false
tensorboard=true
dry_run=false
wall_time=""
train_args=()
extra=""
seed=42
smoothing=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --adapter) need_value "$@"; adapter=$2; shift 2 ;;
        --epochs) need_value "$@"; epochs=$2; shift 2 ;;
        --profile)
            if [[ $# -ge 2 && $2 =~ ^[1-9][0-9]*$ ]]; then profile=$2; shift 2; else profile=20; shift; fi ;;
        --extra-generator) need_value "$@"; extra=$2; mix=plus; shift 2 ;;
        --only-generator) need_value "$@"; extra=$2; mix=only; shift 2 ;;
        --seed) need_value "$@"; seed=$2; shift 2 ;;
        --label-smoothing) need_value "$@"; smoothing=$2; shift 2 ;;
        --resume) resume=true; shift ;;
        --no-tensorboard) tensorboard=false; shift ;;
        --mem) need_value "$@"; memory=$2; shift 2 ;;
        --time) need_value "$@"; wall_time=$2; shift 2 ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; train_args=("$@"); break ;;
        *) die "unknown option '$1'; put train_qwen3.py options after --" ;;
    esac
done

[[ $adapter == lora || $adapter == dora ]] || die "--adapter must be lora or dora"
[[ $epochs =~ ^[1-9][0-9]*$ ]] || die "--epochs must be a positive integer"
[[ $memory =~ ^[1-9][0-9]*[KMGTkmgt]?$ ]] || die "invalid --mem; use e.g. 128G"
if [[ $profile -gt 0 ]] && $resume; then die "--profile and --resume cannot be combined"; fi

name="qwen3-$(echo "$size" | tr 'A-Z' 'a-z')-${adapter}"
train_file=data/cleaned/train.jsonl
val_file=data/cleaned/val.jsonl
suffix=""
if [[ -n $extra ]]; then
    [[ $extra =~ ^[a-z0-9-]+$ ]] || die "invalid --extra-generator name"
    train_file=data/cleaned/train_${mix}_${extra}.jsonl
    val_file=data/cleaned/val_${mix}_${extra}.jsonl
    suffix="-${mix}-${extra}"
fi
[[ $seed =~ ^[0-9]+$ ]] || die "--seed must be a non-negative integer"
[[ $smoothing =~ ^(0|0?\.[0-9]+)$ ]] || die "--label-smoothing must be a number in [0, 1), e.g. 0.1"
[[ $smoothing == .* ]] && smoothing="0$smoothing"
if [[ $smoothing =~ [1-9] ]]; then suffix="${suffix}-ls${smoothing}"; fi
if [[ $seed != 42 ]]; then suffix="${suffix}-s${seed}"; fi
if [[ $profile -gt 0 ]]; then
    mode=profile
    wall_time=${wall_time:-01:00:00}
    out="/tmp/${USER}-${name}-profile"
else
    mode=train
    hours=$((epoch_hours * epochs))
    if [[ -z $wall_time ]]; then
        if [[ $hours -ge 72 ]]; then wall_time=3-00:00:00
        else wall_time="$((hours / 24))-$(printf '%02d' $((hours % 24))):00:00"; fi
    fi
    out="checkpoints/${name}-e${epochs}${suffix}"
fi
[[ $wall_time =~ ^([0-9]+-)?[0-9]+(:[0-5][0-9]){0,2}$ ]] || die "invalid --time format"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$script_dir/.." && pwd)"
if [[ $mode == train ]] && ! $resume && [[ -d "$project_root/$out" ]] && [[ -n "$(ls -A "$project_root/$out")" ]]; then
    die "$out already has files; use --resume to continue it"
fi

for f in "$train_file" "$val_file"; do [[ -f "$project_root/$f" ]] || die "$f not found"; done
python_args=(--train "$train_file" --val "$val_file" --out "$out"
             --size "$size" --adapter "$adapter" --epochs "$epochs" --seed "$seed")
if [[ $smoothing =~ [1-9] ]]; then python_args+=(--label-smoothing "$smoothing"); fi
if [[ $profile -gt 0 ]]; then python_args+=(--profile-steps "$profile"); fi
if $resume; then python_args+=(--resume); fi
if $tensorboard && [[ $profile -eq 0 ]]; then python_args+=(--tensorboard); fi
command=(
    sbatch "--job-name=cs674-${name}-${mode}"
    "--mem=${memory}" "--time=${wall_time}"
    "--chdir=${project_root}"
    "--output=${project_root}/logs/${mode}-${name}-e${epochs}${suffix}-%j.log"
    "${script_dir}/train.sbatch"
    "${python_args[@]}" "${train_args[@]}"
)

printf 'Qwen3-%s | %s | %s | epochs: %s | host RAM: %s | time: %s | output: %s\n' \
    "$size" "${adapter^^}" "$mode" "$epochs" "$memory" "$wall_time" "$out"
printf 'Command:'
printf ' %q' "${command[@]}"
printf '\n'
if $dry_run; then echo "Dry run only: no job submitted."; exit 0; fi
mkdir -p -- "${project_root}/logs"
exec "${command[@]}"
