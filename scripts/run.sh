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

SCENE_NAME="${SCENE_NAME:-bicycle}"
SHARED_SCENE="/home/user/shared/datasets/mipnerf360/${SCENE_NAME}"
LOCAL_OFFICIAL_SCENE="/home/user/shared/datasets/mipnerf360_official/${SCENE_NAME}"
LOCAL_SCENE="/home/user/shared/datasets/mipnerf360_raw/${SCENE_NAME}"
PSEUDO_SCENE="/home/user/shared/datasets/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
USE_OFFICIAL_MAST3R="${USE_OFFICIAL_MAST3R:-auto}"
RUN_MODE="${RUN_MODE:-auto}"
TARGET_STEP="${TARGET_STEP:-279}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
FORCE_RETRAIN="${FORCE_RETRAIN:-0}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"
TRAIN_PERSISTENT_WORKERS="${TRAIN_PERSISTENT_WORKERS:-false}"
JOB_KIND="${JOB_KIND:-ablation_components}"
INCLUDE_CORE_RESCORING="${INCLUDE_CORE_RESCORING:-1}"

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

if [ "$USE_OFFICIAL_MAST3R" = "1" ] && { [ ! -d "$PREPARED_SCENE/images" ] || [ ! -d "$PREPARED_SCENE/sparse" ]; }; then
    echo "Official scene bundle is incomplete: $PREPARED_SCENE" >&2
    echo "Run 'bash /home/user/scripts/download.sh $SCENE_NAME' on the login node before submitting compute jobs." >&2
    exit 1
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

CORE_EXPERIMENT_NAME="${CORE_EXPERIMENT_NAME:-mipnerf360_${SCENE_NAME}_core}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-$CORE_EXPERIMENT_NAME}"

echo "=== 3R-GS paired experiment ==="
date
echo "Source scene: $SOURCE_SCENE"
echo "Scene used for training/eval: $PREPARED_SCENE"
echo "use_official_mast3r=$USE_OFFICIAL_MAST3R"
echo "run_mode=$RUN_MODE"
echo "job_kind=$JOB_KIND"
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

export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"
export NUM_ITERS="${NUM_ITERS:-600}"
export STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"
export MCMC_CAP_MAX="${MCMC_CAP_MAX:-250000}"
export MCMC_EFFECTIVE_REFINE_EVERY="${MCMC_EFFECTIVE_REFINE_EVERY:-10}"
export MCMC_EFFECTIVE_REFINE_STOP="${MCMC_EFFECTIVE_REFINE_STOP:-450}"

train_variant_if_needed() {
    local label="$1"
    local output_dir="$2"
    shift 2

    local existing_ckpt
    existing_ckpt="$(latest_checkpoint_path "$output_dir")"

    if [ "$FORCE_RETRAIN" = "1" ]; then
        rm -rf "$output_dir"
        existing_ckpt=""
    fi

    if [ -n "$existing_ckpt" ]; then
        echo "=== Reusing ${label} checkpoint: ${existing_ckpt} ==="
        return 0
    fi

    echo "=== Training ${label} into ${output_dir} ==="
    "$@"
}

rm -f /home/user/scoring/scores.json

if [ "$JOB_KIND" = "ablation_components" ]; then
    if [ "$USE_OFFICIAL_MAST3R" != "1" ]; then
        echo "ablation_components requires the released official MASt3R scene bundle." >&2
        exit 1
    fi

    ABLATION_EXPERIMENT_NAME="${ABLATION_EXPERIMENT_NAME:-ablation_components}"

    ABLATION_BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline_official"
    ABLATION_MCMC_DIR="/home/user/checkpoints/${SCENE_NAME}_mcmc_only_official"
    ABLATION_MCMC_MLP_DIR="/home/user/checkpoints/${SCENE_NAME}_mcmc_mlp_official"
    ABLATION_FULL_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs_official"

    echo "=== Component ablation run (${NUM_ITERS} effective iterations, steps_scaler=${STEPS_SCALER}) ==="

    train_variant_if_needed \
        "3DGS baseline" \
        "$ABLATION_BASELINE_DIR" \
        bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$ABLATION_BASELINE_DIR"

    train_variant_if_needed \
        "3DGS + MCMC" \
        "$ABLATION_MCMC_DIR" \
        env TRAINER_STRATEGY=mcmc POSE_OPT_TYPE=sfm USE_CORRES_EPIPOLAR_LOSS=0 \
            bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$ABLATION_MCMC_DIR"

    train_variant_if_needed \
        "3DGS + MCMC + MLP" \
        "$ABLATION_MCMC_MLP_DIR" \
        env TRAINER_STRATEGY=mcmc POSE_OPT_TYPE=mlp USE_CORRES_EPIPOLAR_LOSS=0 \
            bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$ABLATION_MCMC_MLP_DIR"

    train_variant_if_needed \
        "3R-GS full" \
        "$ABLATION_FULL_DIR" \
        env TRAINER_STRATEGY=mcmc POSE_OPT_TYPE=mlp USE_CORRES_EPIPOLAR_LOSS=1 \
            bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$ABLATION_FULL_DIR"

    ABLATION_BASELINE_CKPT="$(latest_checkpoint_path "$ABLATION_BASELINE_DIR")"
    ABLATION_MCMC_CKPT="$(latest_checkpoint_path "$ABLATION_MCMC_DIR")"
    ABLATION_MCMC_MLP_CKPT="$(latest_checkpoint_path "$ABLATION_MCMC_MLP_DIR")"
    ABLATION_FULL_CKPT="$(latest_checkpoint_path "$ABLATION_FULL_DIR")"

    for ckpt_path in \
        "$ABLATION_BASELINE_CKPT" \
        "$ABLATION_MCMC_CKPT" \
        "$ABLATION_MCMC_MLP_CKPT" \
        "$ABLATION_FULL_CKPT"; do
        if [ ! -f "$ckpt_path" ]; then
            echo "Missing ablation checkpoint: $ckpt_path" >&2
            exit 1
        fi
    done

    echo "Baseline checkpoint: $ABLATION_BASELINE_CKPT"
    echo "MCMC checkpoint: $ABLATION_MCMC_CKPT"
    echo "MCMC+MLP checkpoint: $ABLATION_MCMC_MLP_CKPT"
    echo "Full checkpoint: $ABLATION_FULL_CKPT"

    bash /home/user/scripts/evaluate.sh "$ABLATION_EXPERIMENT_NAME" "3dgs_only" "$ABLATION_BASELINE_CKPT" "$PREPARED_SCENE"
    bash /home/user/scripts/evaluate.sh "$ABLATION_EXPERIMENT_NAME" "3dgs_plus_mcmc" "$ABLATION_MCMC_CKPT" "$PREPARED_SCENE"
    bash /home/user/scripts/evaluate.sh "$ABLATION_EXPERIMENT_NAME" "3dgs_plus_mcmc_mlp" "$ABLATION_MCMC_MLP_CKPT" "$PREPARED_SCENE"
    bash /home/user/scripts/evaluate.sh "$ABLATION_EXPERIMENT_NAME" "3rgs_full" "$ABLATION_FULL_CKPT" "$PREPARED_SCENE"

    if [ "$INCLUDE_CORE_RESCORING" = "1" ]; then
        bash /home/user/scripts/evaluate.sh "$CORE_EXPERIMENT_NAME" "3dgs_mast3r" "$ABLATION_BASELINE_CKPT" "$PREPARED_SCENE"
        bash /home/user/scripts/evaluate.sh "$CORE_EXPERIMENT_NAME" "3rgs" "$ABLATION_FULL_CKPT" "$PREPARED_SCENE"
    fi
elif [ "$JOB_KIND" = "core_pair" ]; then
    if [ "$RUN_MODE" = "train_eval" ]; then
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
else
    echo "Unsupported JOB_KIND: $JOB_KIND" >&2
    exit 1
fi

"$PYTHON_BIN" /home/user/validate.py --compare
