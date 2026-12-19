#!/bin/bash
# Run the train/test scoring split against the frozen final checkpoints.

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

# Source this rather than running it as a child process; the evaluator needs the
# PYTHONPATH, cache, and TORCH_EXTENSIONS_DIR exports prepared by this script.
source scripts/ensure_gsplat_cuda.sh

export SCENE_DIR="${SCENE_DIR:-/home/user/data/downloads/mipnerf360_official/bicycle}"
export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/home/user/checkpoints}"
export CHECKPOINT_INCLUDE_REGEX="${CHECKPOINT_INCLUDE_REGEX:-^bicycle_(baseline|3rgs)_official$}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-mipnerf360_bicycle_core}"

rm -f scoring/scores_train.json scoring/scores_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

"$PYTHON_BIN" /home/user/eval/merge_slice_scores.py \
    --train_scores scoring/scores_train.json \
    --test_scores scoring/scores_test.json \
    --output scoring/scores.json

echo "=== scores_train.json ==="
"$PYTHON_BIN" -m json.tool scoring/scores_train.json

echo "=== scores_test.json ==="
"$PYTHON_BIN" -m json.tool scoring/scores_test.json

echo "=== scores.json ==="
"$PYTHON_BIN" -m json.tool scoring/scores.json

"$PYTHON_BIN" /home/user/validate.py --compare
