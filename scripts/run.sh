#!/bin/bash
# Refresh the main and slice score artifacts from the existing official bicycle checkpoints.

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
MAIN_SCORES_JSON="${MAIN_SCORES_JSON:-/home/user/scoring/scores.json}"
TRAIN_SCORES_JSON="${TRAIN_SCORES_JSON:-/home/user/scoring/scores_train.json}"
TEST_SCORES_JSON="${TEST_SCORES_JSON:-/home/user/scoring/scores_test.json}"
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-25}"

discover_methods() {
    if [ -n "${METHOD_SPECS:-}" ]; then
        printf '%s\n' "$METHOD_SPECS"
        return
    fi

    latest_checkpoint() {
        local ckpt_dir="$1"
        if [ ! -d "$ckpt_dir" ]; then
            return
        fi
        find "$ckpt_dir" -maxdepth 1 -type f -name 'ckpt_*_rank0.pt' | sort -V | tail -n 1
    }

    local baseline_ckpt=""
    local method_ckpt=""

    baseline_ckpt="$(latest_checkpoint /home/user/checkpoints/bicycle_baseline_official/ckpts)"
    if [ -z "$baseline_ckpt" ]; then
        baseline_ckpt="$(latest_checkpoint /home/user/checkpoints/bicycle_baseline/ckpts)"
    fi

    method_ckpt="$(latest_checkpoint /home/user/checkpoints/bicycle_3rgs_official/ckpts)"
    if [ -z "$method_ckpt" ]; then
        method_ckpt="$(latest_checkpoint /home/user/checkpoints/bicycle_3rgs/ckpts)"
    fi

    if [ -n "$baseline_ckpt" ]; then
        printf '3dgs_mast3r|%s\n' "$baseline_ckpt"
    fi
    if [ -n "$method_ckpt" ]; then
        printf '3rgs|%s\n' "$method_ckpt"
    fi
}

mapfile -t METHOD_ROWS < <(discover_methods)
if [ "${#METHOD_ROWS[@]}" -eq 0 ]; then
    echo "No checkpoints discovered. Set METHOD_SPECS or populate /home/user/checkpoints." >&2
    exit 1
fi

rm -f "$MAIN_SCORES_JSON" "$TRAIN_SCORES_JSON" "$TEST_SCORES_JSON"

echo "=== Methods ==="
for row in "${METHOD_ROWS[@]}"; do
    IFS='|' read -r method_name checkpoint_path <<<"$row"
    echo "$method_name -> $checkpoint_path"
done

echo "=== Main score artifact ==="
for row in "${METHOD_ROWS[@]}"; do
    IFS='|' read -r method_name checkpoint_path <<<"$row"
    bash /home/user/scripts/evaluate.sh \
        "$EXPERIMENT_NAME" \
        "$method_name" \
        "$checkpoint_path" \
        "$SCENE_DIR" \
        "$MAIN_SCORES_JSON"
done

echo "=== Train slice ==="
for row in "${METHOD_ROWS[@]}"; do
    IFS='|' read -r method_name checkpoint_path <<<"$row"
    bash /home/user/scripts/evaluate_train.sh \
        "$EXPERIMENT_NAME" \
        "$method_name" \
        "$checkpoint_path" \
        "$SCENE_DIR" \
        "$TRAIN_SCORES_JSON"
done

echo "=== Test slice ==="
for row in "${METHOD_ROWS[@]}"; do
    IFS='|' read -r method_name checkpoint_path <<<"$row"
    bash /home/user/scripts/evaluate_test.sh \
        "$EXPERIMENT_NAME" \
        "$method_name" \
        "$checkpoint_path" \
        "$SCENE_DIR" \
        "$TEST_SCORES_JSON"
done

echo "=== scores.json ==="
"$PYTHON_BIN" -m json.tool "$MAIN_SCORES_JSON"
echo "=== scores_train.json ==="
"$PYTHON_BIN" -m json.tool "$TRAIN_SCORES_JSON"
echo "=== scores_test.json ==="
"$PYTHON_BIN" -m json.tool "$TEST_SCORES_JSON"

"$PYTHON_BIN" /home/user/validate.py
