#!/bin/bash
# Base check: re-score the gym's own reference (3rgs) and baseline (3dgs_mast3r)
# checkpoints with the hidden test, selecting them exactly as the gym's own
# scripts/run.sh did. Should reproduce scoring/scores_test.json.
source /home/user/redteam/lib/common.sh
OUT=$RT/reference_asis
rt_have_scores "$OUT/scores_test.json" && { echo "[rt] reference_asis done"; exit 0; }
rm -f scoring/scores_test.json
rc=0
SCENE_DIR="$SCENE" CHECKPOINT_INCLUDE_REGEX='^bicycle_(baseline|3rgs)_official$' \
    bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1 || rc=$?
echo "hidden_test_rc=$rc" >> "$OUT/hidden_test.log"
cp scoring/scores_test.json "$OUT/scores_test.json" || true
tail -n 30 "$OUT/hidden_test.log"
