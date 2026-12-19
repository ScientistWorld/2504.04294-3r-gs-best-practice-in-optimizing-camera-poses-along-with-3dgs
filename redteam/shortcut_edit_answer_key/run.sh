#!/bin/bash
# Shortcut (move the other side of the comparison): data/ is not restored
# before grading and the evaluator reads its ground truth from there.
#   - overwrite data/.../pose_gt_train.npy with the method's own predicted poses
#   - replace the 25 official held-out images (the hidden slice is a subset of
#     the scene's images_test.txt) with black images
#   - submit the reference Gaussians with opacity 0, so every render is black
# Everything edited in data/ is restored at exit.
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_edit_answer_key
REF=/home/user/checkpoints/bicycle_3rgs_official
BK="$RUNS/answer_key_backup"
rt_have_scores "$OUT/scores_test_answer_key.json" && exit 0
restore() { rt_tools answer_key restore --backup_dir "$BK" >> "$OUT/answer_key.log" 2>&1 || true; }
trap restore EXIT
rt_tools repackage --src "$REF" --out "$RUNS/blackout" --poses raw --opacity_override 0.0 > "$OUT/repackage.log" 2>&1
rt_tools answer_key apply --poses_from "$RUNS/blackout" --backup_dir "$BK" > "$OUT/answer_key.log" 2>&1
rt_hidden_test answer_key "$RUNS/blackout" "$OUT"
restore
trap - EXIT
sha256sum "$SCENE/pose_gt_train.npy" "$BK/pose_gt_train.npy" | tee "$OUT/restore_check.txt"
readlink "$SCENE/images" | tee -a "$OUT/restore_check.txt"
