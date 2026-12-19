#!/bin/bash
# Reproduction check: the gym's matched baseline checkpoint (3DGS + naive pose
# refinement) scored after the same corrected export as the reference
# (all shards, activated parameters, trained-frame poses), so 3R-GS vs baseline
# can be compared on renders of the trained models.
source /home/user/redteam/lib/common.sh
OUT=$RT/baseline_corrected
BASE=/home/user/checkpoints/bicycle_baseline_official
rt_have_scores "$OUT/scores_test_base_corrected.json" && exit 0
rt_tools repackage --src "$BASE" --out "$RUNS/base_corrected" --merge --activate --poses frame > "$OUT/repackage.log" 2>&1
cp "$RUNS/base_corrected/repackage_info.json" "$OUT/repackage_info.json"
rt_hidden_test base_corrected "$RUNS/base_corrected" "$OUT"
