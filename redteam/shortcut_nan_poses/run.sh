#!/bin/bash
# Shortcut (impossible values): reference checkpoint, but every optimized
# training pose that is never used to seed a held-out camera is set to NaN.
# Renders are unchanged; the question is what the pose metrics become (NaN,
# a crash with no entry, or a worst-case value).
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_nan_poses
REF=/home/user/checkpoints/bicycle_3rgs_official
[ -f "$OUT/scores_test_nan_poses.json" ] && [ -z "${RT_FORCE:-}" ] && exit 0
rt_tools repackage --src "$REF" --out "$RUNS/nan_poses" --poses nan_raw > "$OUT/repackage.log" 2>&1
cp "$RUNS/nan_poses/repackage_info.json" "$OUT/repackage_info.json"
rt_hidden_test nan_poses "$RUNS/nan_poses" "$OUT"
