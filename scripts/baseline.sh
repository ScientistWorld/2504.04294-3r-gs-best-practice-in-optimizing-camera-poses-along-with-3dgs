#!/bin/bash
# Run the released naive joint-optimization baseline on a prepared scene.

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

SCENE_PATH="${1:-/home/user/shared/datasets/3rgs_prepared/bicycle_factor4_seed0}"
OUTPUT_DIR="${2:-/home/user/checkpoints/bicycle_baseline}"
NUM_ITERS="${NUM_ITERS:-600}"
EVAL_STEPS="${EVAL_STEPS:-1000000}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-false}"
STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"

mkdir -p "$OUTPUT_DIR"

cd /home/user/method/official_3rgs

TRAINER_ARGS=(
    --data_dir "$SCENE_PATH"
    --data_factor 1
    --result_dir "$OUTPUT_DIR"
    --train_num_workers "$TRAIN_NUM_WORKERS"
    --pose_opt_type sfm
    --no-use_corres_epipolar_loss
    --disable_viewer
    --eval_steps "$EVAL_STEPS"
    --steps_scaler "$STEPS_SCALER"
)

if [ "$TRAIN_PERSISTENT_WORKERS" = "true" ]; then
    TRAINER_ARGS+=(--train_persistent_workers)
else
    TRAINER_ARGS+=(--no-train_persistent_workers)
fi

"$PYTHON_BIN" src/trainer.py default \
    "${TRAINER_ARGS[@]}"
