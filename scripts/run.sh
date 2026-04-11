#!/bin/bash
# Paired baseline-vs-3R-GS job on a prepared perturbed-pose Mip-NeRF360 scene.

set -euo pipefail

cd /home/user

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

python3 - <<'PY'
import os
import torch
import torch.utils.cpp_extension as jit
from gsplat.cuda._backend import _C

assert torch.cuda.is_available(), "Torch CUDA is unavailable"
assert jit._find_cuda_home(), f"CUDA toolkit not found (CUDA_HOME={os.environ.get('CUDA_HOME')})"
assert _C is not None, "gsplat CUDA backend failed to load"
print(f"Preflight OK: torch CUDA available, CUDA_HOME={os.environ.get('CUDA_HOME')}, find_cuda_home={jit._find_cuda_home()}")
PY

python3 /home/user/data/prepare_pseudo_mast3r.py \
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
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"
export NUM_WORKERS="${NUM_WORKERS:-0}"
export INIT_NUM_GAUSSIANS="${INIT_NUM_GAUSSIANS:-10000}"

echo "=== Full paired run (${NUM_ITERS} iterations per method, init gaussians=${INIT_NUM_GAUSSIANS}, workers=${NUM_WORKERS}, pose_refine_steps=${POSE_REFINE_STEPS}) ==="
bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"

BASELINE_CKPT="$BASELINE_DIR/checkpoints/checkpoint_final.pth"
METHOD_CKPT="$METHOD_DIR/checkpoints/checkpoint_final.pth"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"

python3 /home/user/validate.py --compare || true
