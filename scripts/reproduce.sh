#!/bin/bash
# End-to-end reproduction on a prepared scene.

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

SCENE_NAME="${1:-bicycle}"
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline"
METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs"
EXPERIMENT_NAME="mipnerf360_${SCENE_NAME}_core"
export NUM_ITERS="${NUM_ITERS:-600}"
export STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"
export MCMC_CAP_MAX="${MCMC_CAP_MAX:-250000}"
export MCMC_EFFECTIVE_REFINE_EVERY="${MCMC_EFFECTIVE_REFINE_EVERY:-10}"
export MCMC_EFFECTIVE_REFINE_STOP="${MCMC_EFFECTIVE_REFINE_STOP:-450}"
export SKIP_BASELINE="${SKIP_BASELINE:-auto}"
export SKIP_METHOD="${SKIP_METHOD:-auto}"

if [ ! -f "$PREPARED_SCENE/camera_params.json" ]; then
    echo "Prepared scene not found: $PREPARED_SCENE"
    echo "Run scripts/download.sh or data/prepare_pseudo_mast3r.py first."
    exit 1
fi

source /home/user/scripts/ensure_gsplat_cuda.sh

if [ "$SKIP_BASELINE" = "auto" ]; then
    if ls "$BASELINE_DIR"/ckpts/ckpt_*_rank0.pt >/dev/null 2>&1; then
        SKIP_BASELINE=1
    else
        SKIP_BASELINE=0
    fi
fi

if [ "$SKIP_BASELINE" != "1" ]; then
    bash scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
fi
if [ "$SKIP_METHOD" = "auto" ]; then
    if ls "$METHOD_DIR"/ckpts/ckpt_*_rank0.pt >/dev/null 2>&1; then
        SKIP_METHOD=1
    else
        SKIP_METHOD=0
    fi
fi

if [ "$SKIP_METHOD" != "1" ]; then
    bash scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"
fi

BASELINE_CKPT=$(ls -t "$BASELINE_DIR"/ckpts/ckpt_*_rank0.pt | head -1)
METHOD_CKPT=$(ls -t "$METHOD_DIR"/ckpts/ckpt_*_rank0.pt | head -1)

bash scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"
