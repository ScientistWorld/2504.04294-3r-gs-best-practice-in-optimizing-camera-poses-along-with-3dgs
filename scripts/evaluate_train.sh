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

infer_method_name() {
    local checkpoint_path="$1"
    local result_dir
    result_dir="$(cd "$(dirname "$checkpoint_path")/.." && pwd)"
    basename "$result_dir" | sed -e 's/^bicycle_//' -e 's/_official$//'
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

mapfile -t DISCOVERED_CHECKPOINTS < <(find "$CHECKPOINT_ROOT" -path "*/$CHECKPOINT_GLOB" -type f | sort)
if [ "${#DISCOVERED_CHECKPOINTS[@]}" -eq 0 ]; then
    echo "No checkpoints found under $CHECKPOINT_ROOT matching $CHECKPOINT_GLOB." >&2
    exit 1
fi

for discovered_checkpoint in "${DISCOVERED_CHECKPOINTS[@]}"; do
    evaluate_one \
        "$EXPERIMENT_NAME" \
        "$(infer_method_name "$discovered_checkpoint")" \
        "$discovered_checkpoint" \
        "$SCENE_DIR" \
        "$OUTPUT_JSON" \
        ""
done
