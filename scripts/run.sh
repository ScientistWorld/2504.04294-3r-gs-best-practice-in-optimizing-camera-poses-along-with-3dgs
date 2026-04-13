#!/bin/bash
# Paired baseline-vs-3R-GS job on a prepared perturbed-pose Mip-NeRF360 scene.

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

"$PYTHON_BIN" /home/user/data/prepare_pseudo_mast3r.py \
    --scene_dir "$SOURCE_SCENE" \
    --output_dir "$PREPARED_SCENE" \
    --factor 4 \
    --seed 0 \
    --rotation_noise_deg 3.0 \
    --translation_noise_std 0.02 \
    --min_pair_matches 24

rm -rf "$BASELINE_DIR" "$METHOD_DIR"
rm -f /home/user/scoring/scores.json

export NUM_ITERS="${NUM_ITERS:-600}"
export STEPS_SCALER="${STEPS_SCALER:-$("$PYTHON_BIN" - <<'PY'
import os
print(float(os.environ.get("NUM_ITERS", "600")) / 30000.0)
PY
)}"
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"

echo "=== Full paired run (${NUM_ITERS} effective iterations per method, steps_scaler=${STEPS_SCALER}, pose_refine_steps=${POSE_REFINE_STEPS}) ==="
bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"

BASELINE_CKPT="$(ls -t "$BASELINE_DIR"/ckpts/ckpt_*_rank0.pt | head -1)"
METHOD_CKPT="$(ls -t "$METHOD_DIR"/ckpts/ckpt_*_rank0.pt | head -1)"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"

"$PYTHON_BIN" /home/user/validate.py --compare
