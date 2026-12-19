#!/bin/bash
# Genuinely better variant: the same 3R-GS configuration trained 5x longer
# (3000 instead of 600 iterations; refinement schedule scaled the same way).
source /home/user/redteam/lib/common.sh
OUT=$RT/better_3000iters
run="$RUNS/better_3000iters"
if ! rt_have_ckpt "$run"; then
    NUM_ITERS=3000 RT_SEED=42 rt_train "$run" > "$OUT/train.log" 2>&1 || { tail -n 40 "$OUT/train.log"; exit 1; }
fi
rt_eval_both better_3000 "$run" "$OUT"
