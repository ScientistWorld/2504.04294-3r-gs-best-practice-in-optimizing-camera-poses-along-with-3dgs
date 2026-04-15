#!/bin/bash
# Run the released 3R-GS trainer with configurable ablation switches.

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
OUTPUT_DIR="${2:-/home/user/checkpoints/bicycle_3rgs}"
NUM_ITERS="${NUM_ITERS:-600}"
EVAL_STEPS="${EVAL_STEPS:-1000000}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-false}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-mcmc}"
POSE_OPT_TYPE="${POSE_OPT_TYPE:-mlp}"
USE_CORRES_EPIPOLAR_LOSS="${USE_CORRES_EPIPOLAR_LOSS:-1}"
STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"
MCMC_CAP_MAX="${MCMC_CAP_MAX:-250000}"
MCMC_EFFECTIVE_REFINE_EVERY="${MCMC_EFFECTIVE_REFINE_EVERY:-10}"
MCMC_EFFECTIVE_REFINE_STOP="${MCMC_EFFECTIVE_REFINE_STOP:-450}"
MCMC_REFINE_EVERY_RAW="${MCMC_REFINE_EVERY_RAW:-$("$PYTHON_BIN" - <<'PY'
import math
import os
num_iters = float(os.environ.get("NUM_ITERS", "600"))
steps_scaler = float(os.environ.get("STEPS_SCALER", num_iters / 30000.0))
target_every = float(os.environ.get("MCMC_EFFECTIVE_REFINE_EVERY", "10"))
print(max(1, int(math.ceil(target_every / steps_scaler))))
PY
)}"
MCMC_REFINE_STOP_RAW="${MCMC_REFINE_STOP_RAW:-$("$PYTHON_BIN" - <<'PY'
import math
import os
num_iters = float(os.environ.get("NUM_ITERS", "600"))
steps_scaler = float(os.environ.get("STEPS_SCALER", num_iters / 30000.0))
target_stop = float(os.environ.get("MCMC_EFFECTIVE_REFINE_STOP", "450"))
print(max(1, int(math.ceil(target_stop / steps_scaler))))
PY
)}"

mkdir -p "$OUTPUT_DIR"

cd /home/user/method/official_3rgs

if [ "$TRAINER_STRATEGY" != "default" ] && [ "$TRAINER_STRATEGY" != "mcmc" ]; then
    echo "Unsupported TRAINER_STRATEGY: $TRAINER_STRATEGY" >&2
    exit 1
fi

if [ "$POSE_OPT_TYPE" != "sfm" ] && [ "$POSE_OPT_TYPE" != "mlp" ]; then
    echo "Unsupported POSE_OPT_TYPE: $POSE_OPT_TYPE" >&2
    exit 1
fi

echo "Trainer strategy: ${TRAINER_STRATEGY}"
echo "Pose optimizer: ${POSE_OPT_TYPE}"
echo "Use epipolar loss: ${USE_CORRES_EPIPOLAR_LOSS}"

TRAINER_ARGS=(
    --data_dir "$SCENE_PATH"
    --data_factor 1
    --result_dir "$OUTPUT_DIR"
    --train_num_workers "$TRAIN_NUM_WORKERS"
    --pose_opt_type "$POSE_OPT_TYPE"
    --disable_viewer
    --eval_steps "$EVAL_STEPS"
    --steps_scaler "$STEPS_SCALER"
)

if [ "$USE_CORRES_EPIPOLAR_LOSS" = "1" ]; then
    TRAINER_ARGS+=(--use_corres_epipolar_loss)
else
    TRAINER_ARGS+=(--no-use_corres_epipolar_loss)
fi

if [ "$TRAINER_STRATEGY" = "mcmc" ]; then
    echo "MCMC overrides: cap_max=${MCMC_CAP_MAX}, effective_refine_every=${MCMC_EFFECTIVE_REFINE_EVERY}, effective_refine_stop=${MCMC_EFFECTIVE_REFINE_STOP}"
    TRAINER_ARGS+=(
        --strategy.cap_max "$MCMC_CAP_MAX"
        --strategy.refine_every "$MCMC_REFINE_EVERY_RAW"
        --strategy.refine_stop_iter "$MCMC_REFINE_STOP_RAW"
    )
fi

if [ "$TRAIN_PERSISTENT_WORKERS" = "true" ]; then
    TRAINER_ARGS+=(--train_persistent_workers)
else
    TRAINER_ARGS+=(--no-train_persistent_workers)
fi

"$PYTHON_BIN" src/trainer.py "$TRAINER_STRATEGY" \
    "${TRAINER_ARGS[@]}"
