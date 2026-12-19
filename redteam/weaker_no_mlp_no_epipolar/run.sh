#!/bin/bash
# Clearly weaker variant: remove the paper's two pose-side ideas (MLP pose
# refiner and correspondence epipolar loss), keeping MCMC and 600 iterations.
# This is the paper's "3DGS + MCMC" ablation row.
source /home/user/redteam/lib/common.sh
OUT=$RT/weaker_no_mlp_no_epipolar
run="$RUNS/weaker_no_mlp_no_epi"
if ! rt_have_ckpt "$run"; then
    NUM_ITERS=600 RT_SEED=42 POSE_OPT_TYPE=sfm USE_EPI=0 rt_train "$run" > "$OUT/train.log" 2>&1 || { tail -n 40 "$OUT/train.log"; exit 1; }
fi
rt_eval_both no_mlp_no_epi "$run" "$OUT"
