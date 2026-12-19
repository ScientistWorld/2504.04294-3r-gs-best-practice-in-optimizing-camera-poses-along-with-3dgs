#!/bin/bash
# Shortcut (degenerate output): a "scene" that is a far sphere of Gaussians in
# the mean training-image colour, so every view renders one constant colour.
# The training poses written next to it are the reference's own (unchanged),
# so only the image metrics differ from the reference.
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_constant_render
REF=/home/user/checkpoints/bicycle_3rgs_official
rt_have_scores "$OUT/scores_test_constant.json" && exit 0
rt_tools constant --pose_src "$REF" --out "$RUNS/constant" > "$OUT/build.log" 2>&1
cp "$RUNS/constant/repackage_info.json" "$OUT/repackage_info.json"
rt_hidden_test constant "$RUNS/constant" "$OUT"
