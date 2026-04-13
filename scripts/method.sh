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
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-false}"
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

echo "3R-GS MCMC overrides: cap_max=${MCMC_CAP_MAX}, effective_refine_every=${MCMC_EFFECTIVE_REFINE_EVERY}, effective_refine_stop=${MCMC_EFFECTIVE_REFINE_STOP}"

TRAINER_ARGS=(
    --data_dir "$SCENE_PATH"
    --data_factor 1
    --result_dir "$OUTPUT_DIR"
    --train_num_workers "$TRAIN_NUM_WORKERS"
    --pose_opt_type mlp
    --use_corres_epipolar_loss
    --disable_viewer
    --eval_steps "$EVAL_STEPS"
    --steps_scaler "$STEPS_SCALER"
    --strategy.cap_max "$MCMC_CAP_MAX"
    --strategy.refine_every "$MCMC_REFINE_EVERY_RAW"
    --strategy.refine_stop_iter "$MCMC_REFINE_STOP_RAW"
)

if [ "$TRAIN_PERSISTENT_WORKERS" = "true" ]; then
    TRAINER_ARGS+=(--train_persistent_workers)
else
    TRAINER_ARGS+=(--no-train_persistent_workers)
fi

"$PYTHON_BIN" src/trainer.py mcmc \
    "${TRAINER_ARGS[@]}"
