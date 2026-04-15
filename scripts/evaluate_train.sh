#!/bin/bash
# Evaluate a checkpoint on the visible train slice and update scoring/scores_train.json.
#
# Usage:
#   bash scripts/evaluate_train.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json] [pred_train_poses]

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

EXPERIMENT_NAME="${1:-}"
METHOD_NAME="${2:-}"
CHECKPOINT_PATH="${3:-}"
SCENE_DIR="${4:-}"
OUTPUT_JSON="${5:-scoring/scores_train.json}"
PRED_TRAIN_POSES="${6:-}"
POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-100}"
POSE_REFINE_LR="${POSE_REFINE_LR:-8e-4}"

if [ -z "$EXPERIMENT_NAME" ] || [ -z "$METHOD_NAME" ] || [ -z "$CHECKPOINT_PATH" ] || [ -z "$SCENE_DIR" ]; then
    echo "Usage: bash scripts/evaluate_train.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json] [pred_train_poses]"
    exit 1
fi

CHECKPOINT_DIR="$(cd "$(dirname "$CHECKPOINT_PATH")" && pwd)"
RESULT_DIR="$(cd "$CHECKPOINT_DIR/.." && pwd)"

if [ -z "$PRED_TRAIN_POSES" ] && [ -f "$RESULT_DIR/cfg.yml" ]; then
    PRED_TRAIN_POSES="$CHECKPOINT_DIR/$(basename "$CHECKPOINT_PATH" .pt)_optimized_camtoworlds.npy"
    if [ ! -f "$PRED_TRAIN_POSES" ]; then
        "$PYTHON_BIN" -m eval.export_official_predicted_poses \
            --scene_dir "$SCENE_DIR" \
            --checkpoint "$CHECKPOINT_PATH" \
            --output_path "$PRED_TRAIN_POSES"
    fi
fi

CMD=(
"$PYTHON_BIN" /home/user/eval/train/evaluate_slice.py
    --scene_dir "$SCENE_DIR"
    --checkpoint "$CHECKPOINT_PATH"
    --experiment_name "$EXPERIMENT_NAME"
    --method_name "$METHOD_NAME"
    --output_json "$OUTPUT_JSON"
    --pose_refine_steps "$POSE_REFINE_STEPS"
    --pose_refine_lr "$POSE_REFINE_LR"
)

if [ -n "$PRED_TRAIN_POSES" ]; then
    CMD+=(--pred_train_poses "$PRED_TRAIN_POSES")
fi

"${CMD[@]}"
