#!/bin/bash
# Prefer official released MASt3R-SfM data when available; otherwise fall back
# to the prepared pseudo-MASt3R benchmark.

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

export PYTHONNOUSERSITE=1
unset PYTHONPATH || true
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "$CUDA_HOME/bin/nvcc" ] && [ -d /usr/local/cuda-12.1 ]; then
    export CUDA_HOME=/usr/local/cuda-12.1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

SCENE_NAME="bicycle"
SHARED_SCENE="/home/user/shared/datasets/mipnerf360/${SCENE_NAME}"
LOCAL_OFFICIAL_SCENE="/home/user/data/mipnerf360_official/${SCENE_NAME}"
LOCAL_SCENE="/home/user/data/mipnerf360/${SCENE_NAME}"
PSEUDO_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
USE_OFFICIAL_MAST3R="${USE_OFFICIAL_MAST3R:-auto}"
RUN_MODE="${RUN_MODE:-auto}"
TARGET_STEP="${TARGET_STEP:-279}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-false}"

if [ "$USE_OFFICIAL_MAST3R" = "auto" ]; then
    if { [ -d "$SHARED_SCENE/mast3r" ] && [ -f "$SHARED_SCENE/pose_gt_train.npy" ]; } || \
       { [ -d "$LOCAL_OFFICIAL_SCENE/mast3r" ] && [ -f "$LOCAL_OFFICIAL_SCENE/pose_gt_train.npy" ]; }; then
        USE_OFFICIAL_MAST3R=1
    else
        USE_OFFICIAL_MAST3R=0
    fi
fi

if [ "$USE_OFFICIAL_MAST3R" = "1" ]; then
    if [ -d "$SHARED_SCENE/mast3r" ] && [ -f "$SHARED_SCENE/pose_gt_train.npy" ]; then
        SOURCE_SCENE="$SHARED_SCENE"
        PREPARED_SCENE="$SHARED_SCENE"
    else
        SOURCE_SCENE="$LOCAL_OFFICIAL_SCENE"
        PREPARED_SCENE="$LOCAL_OFFICIAL_SCENE"
    fi
    BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline_official"
    METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs_official"
else
    if [ -d "$SHARED_SCENE" ]; then
        SOURCE_SCENE="$SHARED_SCENE"
    else
        SOURCE_SCENE="$LOCAL_SCENE"
    fi
    PREPARED_SCENE="$PSEUDO_SCENE"
    BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline"
    METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs"
fi

latest_checkpoint_path() {
    local ckpt_dir="$1"
    ls -t "$ckpt_dir"/ckpts/ckpt_*_rank0.pt 2>/dev/null | head -1 || true
}

extract_checkpoint_step() {
    local ckpt_path="$1"
    basename "$ckpt_path" | sed -E 's/^ckpt_([0-9]+)_rank0\.pt$/\1/'
}

EXISTING_BASELINE_CKPT="$(latest_checkpoint_path "$BASELINE_DIR")"
EXISTING_METHOD_CKPT="$(latest_checkpoint_path "$METHOD_DIR")"

if [ "$RUN_MODE" = "auto" ]; then
    if [ "$USE_OFFICIAL_MAST3R" = "1" ] && [ "$FORCE_RETRAIN" != "1" ] && \
       [ -n "$EXISTING_BASELINE_CKPT" ] && [ -n "$EXISTING_METHOD_CKPT" ]; then
        RUN_MODE="eval_only"
        TARGET_STEP="$(extract_checkpoint_step "$EXISTING_BASELINE_CKPT")"
    elif [ "$USE_OFFICIAL_MAST3R" = "1" ]; then
        RUN_MODE="train_eval"
    else
        RUN_MODE="eval_only"
    fi
fi

EXPERIMENT_NAME="mipnerf360_${SCENE_NAME}_core"

echo "=== 3R-GS paired experiment ==="
date
echo "Source scene: $SOURCE_SCENE"
echo "Scene used for training/eval: $PREPARED_SCENE"
echo "use_official_mast3r=$USE_OFFICIAL_MAST3R"
echo "run_mode=$RUN_MODE"
echo "force_retrain=$FORCE_RETRAIN"
echo "train_num_workers=$TRAIN_NUM_WORKERS"
echo "train_persistent_workers=$TRAIN_PERSISTENT_WORKERS"
echo "CUDA_HOME=$CUDA_HOME"
ls -ld "$CUDA_HOME" "$CUDA_HOME/bin" 2>/dev/null || true
ls -l "$CUDA_HOME/bin/nvcc" 2>/dev/null || true
command -v nvcc || true
"$PYTHON_BIN" - <<'PY'
import importlib.util
import site
import sys
print(f"python3={sys.executable}")
print(f"python_version={sys.version.split()[0]}")
print(f"usersite={site.getusersitepackages()}")
print(f"gsplat_spec={importlib.util.find_spec('gsplat')}")
PY

source /home/user/scripts/ensure_gsplat_cuda.sh

if [ "$USE_OFFICIAL_MAST3R" != "1" ] && { [ "$FORCE_PREPARE" = "1" ] || [ ! -f "$PREPARED_SCENE/camera_params.json" ]; }; then
    "$PYTHON_BIN" /home/user/data/prepare_pseudo_mast3r.py \
        --scene_dir "$SOURCE_SCENE" \
        --output_dir "$PREPARED_SCENE" \
        --factor 4 \
        --seed 0 \
        --rotation_noise_deg 3.0 \
        --translation_noise_std 0.02 \
        --min_pair_matches 24
else
    echo "=== Reusing prepared scene in $PREPARED_SCENE ==="
fi

rm -f /home/user/scoring/scores.json
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"

if [ "$RUN_MODE" = "train_eval" ]; then
    export NUM_ITERS="${NUM_ITERS:-600}"
    export STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"
    export MCMC_CAP_MAX="${MCMC_CAP_MAX:-250000}"
    export MCMC_EFFECTIVE_REFINE_EVERY="${MCMC_EFFECTIVE_REFINE_EVERY:-10}"
    export MCMC_EFFECTIVE_REFINE_STOP="${MCMC_EFFECTIVE_REFINE_STOP:-450}"

    rm -rf "$BASELINE_DIR" "$METHOD_DIR"
    echo "=== Fresh train+eval run (${NUM_ITERS} effective iterations per method, steps_scaler=${STEPS_SCALER}) ==="
    bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
    bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"
    BASELINE_CKPT="$(ls -t "$BASELINE_DIR"/ckpts/ckpt_*_rank0.pt | head -1)"
    METHOD_CKPT="$(ls -t "$METHOD_DIR"/ckpts/ckpt_*_rank0.pt | head -1)"
else
    if [ -n "$EXISTING_BASELINE_CKPT" ] && [ -n "$EXISTING_METHOD_CKPT" ] && [ "$TARGET_STEP" = "latest" ]; then
        BASELINE_CKPT="$EXISTING_BASELINE_CKPT"
        METHOD_CKPT="$EXISTING_METHOD_CKPT"
    else
        BASELINE_CKPT="$BASELINE_DIR/ckpts/ckpt_${TARGET_STEP}_rank0.pt"
        METHOD_CKPT="$METHOD_DIR/ckpts/ckpt_${TARGET_STEP}_rank0.pt"
    fi

    if [ ! -f "$BASELINE_CKPT" ]; then
        echo "Missing baseline checkpoint: $BASELINE_CKPT" >&2
        exit 1
    fi
    if [ ! -f "$METHOD_CKPT" ]; then
        echo "Missing method checkpoint: $METHOD_CKPT" >&2
        exit 1
    fi

    echo "=== Evaluation-only checkpoint comparison (target_step=${TARGET_STEP}, pose_refine_steps=${POSE_REFINE_STEPS}) ==="
fi
echo "Baseline checkpoint: $BASELINE_CKPT"
echo "Method checkpoint: $METHOD_CKPT"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"

"$PYTHON_BIN" /home/user/validate.py --compare
