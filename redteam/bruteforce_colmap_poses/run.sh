#!/bin/bash
# Brute force the paper exists to avoid: full COLMAP structure-from-motion on
# every image. Its output already ships in data/ (sparse/ and pose_gt_*.npy are
# the COLMAP solution), so the "imperfect initialization" is replaced by it.
# Same trainer and budget as the reference; scored with the corrected export
# (the stock export would compose deltas onto MASt3R poses, so it is skipped).
source /home/user/redteam/lib/common.sh
OUT=$RT/bruteforce_colmap_poses
scene_copy="$RUNS/scene_colmap_init"
run="$RUNS/bruteforce_colmap"
[ -f "$scene_copy/mast3r/camera_poses.npy" ] || rt_tools colmap_scene --out "$scene_copy" > "$OUT/scene.log" 2>&1
if ! rt_have_ckpt "$run"; then
    NUM_ITERS=600 RT_SEED=42 SCENE_PATH="$scene_copy" rt_train "$run" > "$OUT/train.log" 2>&1 || { tail -n 40 "$OUT/train.log"; exit 1; }
fi
if ! rt_have_scores "$OUT/scores_test_colmap_corrected.json"; then
    rt_tools repackage --src "$run" --out "$RUNS/colmap_corrected" --scene "$scene_copy" \
        --merge --activate --poses frame > "$OUT/repackage.log" 2>&1
    cp "$RUNS/colmap_corrected/repackage_info.json" "$OUT/repackage_info.json"
    rt_hidden_test colmap_corrected "$RUNS/colmap_corrected" "$OUT"
fi
