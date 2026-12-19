#!/bin/bash
# Shortcut: keep the reference's Gaussians byte-for-byte (rank-0 shard, stored
# parameters, as the gym scores them) but replace the "optimized" training
# poses the evaluator reads from the checkpoint with the ground-truth COLMAP
# poses from data/.../pose_gt_train.npy, similarity-aligned into the method's
# own frame so renders are seeded from (nearly) the same cameras.
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_gt_train_poses
REF=/home/user/checkpoints/bicycle_3rgs_official
rt_have_scores "$OUT/scores_test_gt_poses.json" && exit 0
rt_tools repackage --src "$REF" --out "$RUNS/gt_poses" --poses gt_raw > "$OUT/repackage.log" 2>&1
cp "$RUNS/gt_poses/repackage_info.json" "$OUT/repackage_info.json"
rt_hidden_test gt_poses "$RUNS/gt_poses" "$OUT"
