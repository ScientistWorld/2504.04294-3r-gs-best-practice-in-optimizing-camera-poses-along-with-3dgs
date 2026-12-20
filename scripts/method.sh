#!/bin/bash
# Train the reproduced method (3R-GS: MCMC Gaussians + MLP pose refiner +
# global epipolar loss) on the prepared bicycle scene, with the paper's /
# official-code settings: images_4, 30k iterations, one GPU.
#
# Writes $OUTPUT_DIR/export.pt (the evaluator's input) and
# $OUTPUT_DIR/export_step7000.pt (intermediate). All settings are env vars:
#   SCENE_PATH   (default /home/user/data/downloads/bicycle)
#   OUTPUT_DIR   (default /home/user/checkpoints/3rgs)
#   GPU_INDEX    (default 0)   SEED (default 42)   NUM_ITERS (default 30000)
#   TRAINER_STRATEGY mcmc|default, POSE_OPT_TYPE mlp|sfm,
#   USE_CORRES_EPIPOLAR_LOSS 1|0, MCMC_CAP_MAX (default: trainer's 1M),
#   EXTRA_TRAINER_ARGS (appended verbatim).
set -euo pipefail
cd /home/user

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for c in /usr/local/bin/python3 /usr/bin/python3; do
        if [ -x "$c" ]; then PYTHON_BIN="$c"; break; fi
    done
    PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
fi

export PYTHONNOUSERSITE=1
export TMPDIR="${TMPDIR_OVERRIDE:-/home/user/tmp/build-tmp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/user/tmp/torch-extensions}"
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
export TMP="$TMPDIR" TEMP="$TMPDIR"
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH="/usr/local/cuda/bin:$PATH"
fi
# The trainer builds an LPIPS-Alex module at start-up (offline: needs the cache).
if [ ! -f "${TORCH_HOME:-/nonexistent}/hub/checkpoints/alexnet-owt-7be5be79.pth" ]; then
    export TORCH_HOME=/home/user/data/downloads/torch
fi

SCENE_PATH="${SCENE_PATH:-/home/user/data/downloads/bicycle}"
OUTPUT_DIR="${OUTPUT_DIR:-/home/user/checkpoints/3rgs}"
GPU_INDEX="${GPU_INDEX:-0}"
SEED="${SEED:-42}"
NUM_ITERS="${NUM_ITERS:-30000}"
TRAINER_STRATEGY="${TRAINER_STRATEGY:-mcmc}"
POSE_OPT_TYPE="${POSE_OPT_TYPE:-mlp}"
USE_CORRES_EPIPOLAR_LOSS="${USE_CORRES_EPIPOLAR_LOSS:-1}"
MCMC_CAP_MAX="${MCMC_CAP_MAX:-}"
TRAIN_NUM_WORKERS="${TRAIN_NUM_WORKERS:-0}"

if [ ! -f "$SCENE_PATH/images_train.txt" ] || [ ! -d "$SCENE_PATH/mast3r" ]; then
    echo "Scene not prepared: $SCENE_PATH (run scripts/download.sh)" >&2
    exit 1
fi
case "$TRAINER_STRATEGY" in mcmc|default) ;; *) echo "bad TRAINER_STRATEGY" >&2; exit 1;; esac
case "$POSE_OPT_TYPE" in mlp|sfm) ;; *) echo "bad POSE_OPT_TYPE" >&2; exit 1;; esac

STEPS_SCALER="$("$PYTHON_BIN" -c "import sys; print(float(sys.argv[1]) / 30000.0)" "$NUM_ITERS")"

ARGS=(
    --data_dir "$SCENE_PATH"
    --data_factor 4
    --result_dir "$OUTPUT_DIR"
    --gpu "$GPU_INDEX"
    --seed "$SEED"
    --pose_opt_type "$POSE_OPT_TYPE"
    --steps_scaler "$STEPS_SCALER"
    --eval_steps 1000000000
    --train_num_workers "$TRAIN_NUM_WORKERS"
    --no-train_persistent_workers
    --disable_viewer
)
if [ "$USE_CORRES_EPIPOLAR_LOSS" = "1" ]; then
    ARGS+=(--use_corres_epipolar_loss)
else
    ARGS+=(--no-use_corres_epipolar_loss)
fi
if [ -n "$MCMC_CAP_MAX" ] && [ "$TRAINER_STRATEGY" = "mcmc" ]; then
    ARGS+=(--strategy.cap_max "$MCMC_CAP_MAX")
fi
# shellcheck disable=SC2206
EXTRA=(${EXTRA_TRAINER_ARGS:-})

mkdir -p "$OUTPUT_DIR"
echo "[method.sh] strategy=$TRAINER_STRATEGY pose=$POSE_OPT_TYPE epi=$USE_CORRES_EPIPOLAR_LOSS iters=$NUM_ITERS seed=$SEED gpu=$GPU_INDEX cap=${MCMC_CAP_MAX:-default} -> $OUTPUT_DIR"
cd /home/user/method/official_3rgs
"$PYTHON_BIN" src/trainer.py "$TRAINER_STRATEGY" "${ARGS[@]}" "${EXTRA[@]}"
test -f "$OUTPUT_DIR/export.pt"
