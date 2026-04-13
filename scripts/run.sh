#!/bin/bash
# Evaluation-only checkpoint comparison on a prepared perturbed-pose Mip-NeRF360 scene.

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
if [ -d "/home/user/shared/datasets/mipnerf360/${SCENE_NAME}" ]; then
    SOURCE_SCENE="/home/user/shared/datasets/mipnerf360/${SCENE_NAME}"
else
    SOURCE_SCENE="/home/user/data/mipnerf360/${SCENE_NAME}"
fi
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline"
METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs"
EXPERIMENT_NAME="mipnerf360_${SCENE_NAME}_core"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
TARGET_STEP="${TARGET_STEP:-279}"

echo "=== 3R-GS paired experiment ==="
date
echo "Source scene: $SOURCE_SCENE"
echo "Prepared scene: $PREPARED_SCENE"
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

if [ "$FORCE_PREPARE" = "1" ] || [ ! -f "$PREPARED_SCENE/camera_params.json" ]; then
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
BASELINE_CKPT="$BASELINE_DIR/ckpts/ckpt_${TARGET_STEP}_rank0.pt"
METHOD_CKPT="$METHOD_DIR/ckpts/ckpt_${TARGET_STEP}_rank0.pt"

if [ ! -f "$BASELINE_CKPT" ]; then
    echo "Missing baseline checkpoint: $BASELINE_CKPT" >&2
    exit 1
fi
if [ ! -f "$METHOD_CKPT" ]; then
    echo "Missing method checkpoint: $METHOD_CKPT" >&2
    exit 1
fi

echo "=== Evaluation-only checkpoint comparison (target_step=${TARGET_STEP}, pose_refine_steps=${POSE_REFINE_STEPS}) ==="
echo "Baseline checkpoint: $BASELINE_CKPT"
echo "Method checkpoint: $METHOD_CKPT"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"

"$PYTHON_BIN" /home/user/validate.py --compare
