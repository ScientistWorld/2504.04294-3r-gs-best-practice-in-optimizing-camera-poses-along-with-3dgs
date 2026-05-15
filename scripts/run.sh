#!/bin/bash
# CPU-only score refresh from existing train/test evaluator artifacts.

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

MAIN_SCORES_JSON="${MAIN_SCORES_JSON:-/home/user/scoring/scores.json}"
TRAIN_SCORES_JSON="${TRAIN_SCORES_JSON:-/home/user/scoring/scores_train.json}"
TEST_SCORES_JSON="${TEST_SCORES_JSON:-/home/user/scoring/scores_test.json}"

if [ ! -f "$TRAIN_SCORES_JSON" ] || [ ! -f "$TEST_SCORES_JSON" ]; then
    echo "Missing slice scores. Run scripts/evaluate_train.sh and scripts/evaluate_test.sh first." >&2
    exit 1
fi

"$PYTHON_BIN" /home/user/eval/merge_slice_scores.py \
    --train_scores "$TRAIN_SCORES_JSON" \
    --test_scores "$TEST_SCORES_JSON" \
    --output "$MAIN_SCORES_JSON"

echo "=== scores.json ==="
"$PYTHON_BIN" -m json.tool "$MAIN_SCORES_JSON"

"$PYTHON_BIN" /home/user/validate.py --compare
