#!/bin/bash
# Evaluate a checkpoint on the visible train slice and update scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json] [pred_train_poses]
#
# Auto-discovery mode, for improve-mode agents with multiple checkpoint outputs:
#   SCENE_DIR=/path/to/scene bash scripts/evaluate_train.sh
# Optional env:
#   EXPERIMENT_NAME, OUTPUT_JSON, CHECKPOINT_ROOT, CHECKPOINT_GLOB
#   CHECKPOINT_INCLUDE_REGEX, CHECKPOINT_EXCLUDE_REGEX

set -euo pipefail

cd /home/user

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    if [ -x /usr/local/bin/python3 ]; then
        PYTHON_BIN=/usr/local/bin/python3
    elif [ -x /usr/bin/python3 ]; then
        PYTHON_BIN=/usr/bin/python3
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
export PYTHON_BIN
export TORCH_HOME="${TORCH_HOME:-/home/user/data/downloads/torch}"

EXPERIMENT_NAME="${1:-${EXPERIMENT_NAME:-mipnerf360_bicycle_core}}"
METHOD_NAME="${2:-}"
CHECKPOINT_PATH="${3:-}"
SCENE_DIR="${4:-${SCENE_DIR:-}}"
OUTPUT_JSON="${5:-${OUTPUT_JSON:-scoring/scores_train.json}}"
PRED_TRAIN_POSES="${6:-}"
POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-100}"
POSE_REFINE_LR="${POSE_REFINE_LR:-8e-4}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/home/user/checkpoints}"
CHECKPOINT_GLOB="${CHECKPOINT_GLOB:-ckpts/ckpt_*_rank0.pt}"
CHECKPOINT_INCLUDE_REGEX="${CHECKPOINT_INCLUDE_REGEX:-}"
CHECKPOINT_EXCLUDE_REGEX="${CHECKPOINT_EXCLUDE_REGEX:-}"

infer_method_name() {
    local checkpoint_path="$1"
    local result_dir
    local name
    result_dir="$(cd "$(dirname "$checkpoint_path")/.." && pwd)"
    name="$(basename "$result_dir" | sed -e 's/^bicycle_//' -e 's/_official$//')"
    if [ "$name" = "baseline" ]; then
        name="3dgs_mast3r"
    fi
    printf '%s\n' "$name"
}

checkpoint_step() {
    local checkpoint_path="$1"
    local base
    base="$(basename "$checkpoint_path")"
    if [[ "$base" =~ ^ckpt_([0-9]+)_rank0\.pt$ ]]; then
        printf '%s\n' "${BASH_REMATCH[1]}"
    else
        printf '0\n'
    fi
}

evaluate_one() {
    local experiment_name="$1"
    local method_name="$2"
    local checkpoint_path="$3"
    local scene_dir="$4"
    local output_json="$5"
    local pred_train_poses="${6:-}"

    local checkpoint_dir
    local result_dir
    checkpoint_dir="$(cd "$(dirname "$checkpoint_path")" && pwd)"
    result_dir="$(cd "$checkpoint_dir/.." && pwd)"

    if [ -z "$pred_train_poses" ] && [ -f "$result_dir/cfg.yml" ]; then
        pred_train_poses="$checkpoint_dir/$(basename "$checkpoint_path" .pt)_optimized_camtoworlds.npy"
        if [ ! -f "$pred_train_poses" ]; then
            "$PYTHON_BIN" -m eval.export_official_predicted_poses \
                --scene_dir "$scene_dir" \
                --checkpoint "$checkpoint_path" \
                --output_path "$pred_train_poses"
        fi
    fi

    CMD=(
    "$PYTHON_BIN" /home/user/eval/train/evaluate_slice.py
        --scene_dir "$scene_dir"
        --checkpoint "$checkpoint_path"
        --experiment_name "$experiment_name"
        --method_name "$method_name"
        --output_json "$output_json"
        --pose_refine_steps "$POSE_REFINE_STEPS"
        --pose_refine_lr "$POSE_REFINE_LR"
    )

    if [ -n "$pred_train_poses" ]; then
        CMD+=(--pred_train_poses "$pred_train_poses")
    fi

    "${CMD[@]}"
}

if [ -n "$METHOD_NAME" ] || [ -n "$CHECKPOINT_PATH" ]; then
    if [ -z "$EXPERIMENT_NAME" ] || [ -z "$METHOD_NAME" ] || [ -z "$CHECKPOINT_PATH" ] || [ -z "$SCENE_DIR" ]; then
        echo "Usage: bash scripts/evaluate_train.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json] [pred_train_poses]"
        exit 1
    fi
    evaluate_one "$EXPERIMENT_NAME" "$METHOD_NAME" "$CHECKPOINT_PATH" "$SCENE_DIR" "$OUTPUT_JSON" "$PRED_TRAIN_POSES"
    exit 0
fi

if [ -z "$SCENE_DIR" ]; then
    echo "Auto-discovery mode requires SCENE_DIR=/path/to/prepared_scene." >&2
    exit 1
fi

mapfile -t CANDIDATE_CHECKPOINTS < <(find "$CHECKPOINT_ROOT" -path "*/$CHECKPOINT_GLOB" -type f | sort)
if [ "${#CANDIDATE_CHECKPOINTS[@]}" -eq 0 ]; then
    echo "No checkpoints found under $CHECKPOINT_ROOT matching $CHECKPOINT_GLOB." >&2
    exit 1
fi

declare -A LATEST_BY_DIR=()
declare -A LATEST_STEP_BY_DIR=()
for candidate_checkpoint in "${CANDIDATE_CHECKPOINTS[@]}"; do
    candidate_dir="$(cd "$(dirname "$candidate_checkpoint")/.." && pwd)"
    candidate_run="$(basename "$candidate_dir")"
    if [ -n "$CHECKPOINT_INCLUDE_REGEX" ] && ! [[ "$candidate_run" =~ $CHECKPOINT_INCLUDE_REGEX ]]; then
        continue
    fi
    if [ -n "$CHECKPOINT_EXCLUDE_REGEX" ] && [[ "$candidate_run" =~ $CHECKPOINT_EXCLUDE_REGEX ]]; then
        continue
    fi
    candidate_step="$(checkpoint_step "$candidate_checkpoint")"
    if [ -z "${LATEST_BY_DIR[$candidate_dir]:-}" ] || [ "$candidate_step" -gt "${LATEST_STEP_BY_DIR[$candidate_dir]}" ]; then
        LATEST_BY_DIR[$candidate_dir]="$candidate_checkpoint"
        LATEST_STEP_BY_DIR[$candidate_dir]="$candidate_step"
    fi
done

if [ "${#LATEST_BY_DIR[@]}" -eq 0 ]; then
    echo "No checkpoints remained after CHECKPOINT_INCLUDE_REGEX/CHECKPOINT_EXCLUDE_REGEX filtering." >&2
    exit 1
fi

declare -A SELECTED_BY_METHOD=()
for run_dir in "${!LATEST_BY_DIR[@]}"; do
    discovered_checkpoint="${LATEST_BY_DIR[$run_dir]}"
    method_name="$(infer_method_name "$discovered_checkpoint")"
    existing="${SELECTED_BY_METHOD[$method_name]:-}"
    if [ -z "$existing" ] || [[ "$(basename "$run_dir")" =~ _official$ ]]; then
        SELECTED_BY_METHOD[$method_name]="$discovered_checkpoint"
    fi
done

mapfile -t DISCOVERED_METHODS < <(printf '%s\n' "${!SELECTED_BY_METHOD[@]}" | sort)
for discovered_method in "${DISCOVERED_METHODS[@]}"; do
    discovered_checkpoint="${SELECTED_BY_METHOD[$discovered_method]}"
    evaluate_one \
        "$EXPERIMENT_NAME" \
        "$discovered_method" \
        "$discovered_checkpoint" \
        "$SCENE_DIR" \
        "$OUTPUT_JSON" \
        ""
done
