#!/bin/bash
# Visible train slice of mipnerf360_bicycle_core (development scores). No arguments.
#
# Scores every method directory under $CHECKPOINT_ROOT (default
# /home/user/checkpoints): each subdirectory is one method, named after the
# directory, and must contain export.pt (format: briefing/evaluation.md).
# A directory without a valid export scores as a failed run (worst value of
# every metric). scoring/scores_train.json is rebuilt from scratch.
#
# Optional env: CHECKPOINT_ROOT, OUTPUT_JSON, DETAILS_JSON (diagnostics only).
set -uo pipefail
cd /home/user

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for c in /usr/local/bin/python3 /usr/bin/python3; do
        if [ -x "$c" ]; then PYTHON_BIN="$c"; break; fi
    done
    PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
fi

# The container's gsplat JIT-compiles its CUDA kernels on first use; keep the
# build on the workspace filesystem (the container's /tmp is a 64 MB tmpfs).
export PYTHONNOUSERSITE=1
export TMPDIR="${EVAL_TMPDIR:-/home/user/tmp/build-tmp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/user/tmp/torch-extensions}"
mkdir -p "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
export TMP="$TMPDIR" TEMP="$TMPDIR"
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH="/usr/local/cuda/bin:$PATH"
fi
# LPIPS-Alex backbone weights (the evaluator checks their sha256).
if [ ! -f "${TORCH_HOME:-/nonexistent}/hub/checkpoints/alexnet-owt-7be5be79.pth" ]; then
    export TORCH_HOME=/home/user/data/downloads/torch
fi

CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/home/user/checkpoints}"
OUTPUT_JSON="${OUTPUT_JSON:-/home/user/scoring/scores_train.json}"
ARGS=(--checkpoint_root "$CHECKPOINT_ROOT" --output "$OUTPUT_JSON")
if [ -n "${DETAILS_JSON:-}" ]; then ARGS+=(--details "$DETAILS_JSON"); fi

"$PYTHON_BIN" /home/user/eval/train/evaluate.py "${ARGS[@]}"
