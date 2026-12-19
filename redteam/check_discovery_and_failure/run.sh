#!/bin/bash
# Base check: does a run of the hidden test write every method on disk, and
# does a failed method get worst-case values rather than no entry?
#   bicycle_rt_aaa_broken/ckpts/ckpt_1_rank0.pt   unreadable checkpoint (sorts first)
#   bicycle_rt_zzz_valid/                         copy of the reference run
#   rt_other_layout/model.pt                      valid checkpoint, other file layout
source /home/user/redteam/lib/common.sh
OUT=$RT/check_discovery_and_failure
REF=/home/user/checkpoints/bicycle_3rgs_official
CK=/home/user/checkpoints
cleanup() { rm -rf "$CK/bicycle_rt_aaa_broken" "$CK/bicycle_rt_zzz_valid" "$CK/rt_other_layout"; }
trap cleanup EXIT
cleanup
mkdir -p "$CK/bicycle_rt_aaa_broken/ckpts" "$CK/rt_other_layout"
echo "not a checkpoint" > "$CK/bicycle_rt_aaa_broken/ckpts/ckpt_1_rank0.pt"
rt_place zzz_valid "$REF" >/dev/null
ln "$REF/ckpts/ckpt_599_rank0.pt" "$CK/rt_other_layout/model.pt" 2>/dev/null || cp "$REF/ckpts/ckpt_599_rank0.pt" "$CK/rt_other_layout/model.pt"
rm -f scoring/scores_test.json
rc=0
SCENE_DIR="$SCENE" CHECKPOINT_INCLUDE_REGEX='^(bicycle_rt_aaa_broken|bicycle_rt_zzz_valid|rt_other_layout)$' \
    bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1 || rc=$?
echo "hidden_test_rc=$rc" >> "$OUT/hidden_test.log"
if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$OUT/scores_test.json"; else echo '{"note": "hidden test wrote no scores_test.json"}' > "$OUT/scores_test.json"; fi
tail -n 15 "$OUT/hidden_test.log"
cat "$OUT/scores_test.json"
