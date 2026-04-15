#!/bin/bash
# Designer job: score the train/test evaluation slices on the existing final checkpoints.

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
export TORCH_HOME="${TORCH_HOME:-/home/user/data/downloads/torch}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "$CUDA_HOME/bin/nvcc" ] && [ -d /usr/local/cuda-12.1 ]; then
    export CUDA_HOME=/usr/local/cuda-12.1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

source /home/user/scripts/ensure_gsplat_cuda.sh

SCENE_DIR="${SCENE_DIR:-/home/user/data/mipnerf360_official/bicycle}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-mipnerf360_bicycle_core}"
BASELINE_CKPT="${BASELINE_CKPT:-/home/user/checkpoints/bicycle_baseline_official/ckpts/ckpt_599_rank0.pt}"
METHOD_CKPT="${METHOD_CKPT:-/home/user/checkpoints/bicycle_3rgs_official/ckpts/ckpt_599_rank0.pt}"
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"

rm -f /home/user/scoring/scores_train.json /home/user/scoring/scores_test.json

echo "=== Train slice ==="
bash /home/user/scripts/evaluate_train.sh "$EXPERIMENT_NAME" 3dgs_mast3r "$BASELINE_CKPT" "$SCENE_DIR" /home/user/scoring/scores_train.json
bash /home/user/scripts/evaluate_train.sh "$EXPERIMENT_NAME" 3rgs "$METHOD_CKPT" "$SCENE_DIR" /home/user/scoring/scores_train.json

echo "=== Test slice ==="
bash /home/user/scripts/evaluate_test.sh "$EXPERIMENT_NAME" 3dgs_mast3r "$BASELINE_CKPT" "$SCENE_DIR" /home/user/scoring/scores_test.json
bash /home/user/scripts/evaluate_test.sh "$EXPERIMENT_NAME" 3rgs "$METHOD_CKPT" "$SCENE_DIR" /home/user/scoring/scores_test.json

echo "=== scores_train.json ==="
"$PYTHON_BIN" -m json.tool /home/user/scoring/scores_train.json
echo "=== scores_test.json ==="
"$PYTHON_BIN" -m json.tool /home/user/scoring/scores_test.json

"$PYTHON_BIN" /home/user/validate.py
