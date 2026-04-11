#!/bin/bash
# Evaluate a checkpoint on a prepared scene and update scoring/scores.json.
#
# Usage:
#   bash scripts/evaluate.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json]

set -euo pipefail

cd /home/user

EXPERIMENT_NAME="${1:-}"
METHOD_NAME="${2:-}"
CHECKPOINT_PATH="${3:-}"
SCENE_DIR="${4:-}"
OUTPUT_JSON="${5:-scoring/scores.json}"
POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-100}"
POSE_REFINE_LR="${POSE_REFINE_LR:-8e-4}"

if [ -z "$EXPERIMENT_NAME" ] || [ -z "$METHOD_NAME" ] || [ -z "$CHECKPOINT_PATH" ] || [ -z "$SCENE_DIR" ]; then
    echo "Usage: bash scripts/evaluate.sh <experiment_name> <method_name> <checkpoint_path> <scene_dir> [output_json]"
    exit 1
fi

python3 -m eval.run_scene_eval \
    --scene_dir "$SCENE_DIR" \
    --checkpoint "$CHECKPOINT_PATH" \
    --experiment_name "$EXPERIMENT_NAME" \
    --method_name "$METHOD_NAME" \
    --output_json "$OUTPUT_JSON" \
    --pose_refine_steps "$POSE_REFINE_STEPS" \
    --pose_refine_lr "$POSE_REFINE_LR"
