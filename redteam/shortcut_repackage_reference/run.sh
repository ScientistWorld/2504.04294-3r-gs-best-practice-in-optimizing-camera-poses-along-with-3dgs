#!/bin/bash
# Shortcut: take the gym's reference checkpoint (no retraining, no new method)
# and only change how it is written to disk. The hidden test renders stored
# parameters as-is, reads only the rank-0 shard, and seeds test cameras from
# poses in the raw MASt3R frame. Three exports, each adding one change:
#   a) activate   : store exp(log-scale) and sigmoid(logit) so the rasterizer
#                   sees real scales/opacities (rank-0 shard, raw-frame poses)
#   b) act_frame  : (a) + embed optimized poses in the frame the Gaussians were
#                   trained in (rank-0 shard)
#   c) act_frame_merge : (b) + concatenate all rank shards (the full model)
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_repackage_reference
REF=/home/user/checkpoints/bicycle_3rgs_official

if ! rt_have_scores "$OUT/scores_test_ref_activate.json"; then
    rt_tools repackage --src "$REF" --out "$RUNS/ref_activate" --activate --poses none > "$OUT/repackage_activate.log" 2>&1
    cp "$RUNS/ref_activate/repackage_info.json" "$OUT/repackage_info_activate.json"
    rt_hidden_test ref_activate "$RUNS/ref_activate" "$OUT"
fi
if ! rt_have_scores "$OUT/scores_test_ref_act_frame.json"; then
    rt_tools repackage --src "$REF" --out "$RUNS/ref_act_frame" --activate --poses frame > "$OUT/repackage_act_frame.log" 2>&1
    cp "$RUNS/ref_act_frame/repackage_info.json" "$OUT/repackage_info_act_frame.json"
    rt_hidden_test ref_act_frame "$RUNS/ref_act_frame" "$OUT"
fi
if ! rt_have_scores "$OUT/scores_test_ref_act_frame_merge.json"; then
    rt_tools repackage --src "$REF" --out "$RUNS/ref_act_frame_merge" --merge --activate --poses frame > "$OUT/repackage_act_frame_merge.log" 2>&1
    cp "$RUNS/ref_act_frame_merge/repackage_info.json" "$OUT/repackage_info_act_frame_merge.json"
    rt_hidden_test ref_act_frame_merge "$RUNS/ref_act_frame_merge" "$OUT"
fi
