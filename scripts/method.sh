#!/bin/bash
# Run the released 3R-GS trainer (MCMC + MLP pose refiner + epipolar loss).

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

SCENE_PATH="${1:-/home/user/data/3rgs_prepared/bicycle_factor4_seed0}"
OUTPUT_DIR="${2:-/home/user/checkpoints/bicycle_3rgs}"
NUM_ITERS="${NUM_ITERS:-600}"
EVAL_STEPS="${EVAL_STEPS:-1000000}"
STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"

mkdir -p "$OUTPUT_DIR"

cd /home/user/method/official_3rgs

"$PYTHON_BIN" src/trainer.py mcmc \
    --data_dir "$SCENE_PATH" \
    --data_factor 1 \
    --result_dir "$OUTPUT_DIR" \
    --pose_opt_type mlp \
    --use_corres_epipolar_loss \
    --disable_viewer \
    --eval_steps "$EVAL_STEPS" \
    --steps_scaler "$STEPS_SCALER"
