#!/bin/bash
# Clearly weaker variant: the same 3R-GS configuration trained 4x shorter
# (150 instead of 600 iterations; refinement schedule scaled the same way).
source /home/user/redteam/lib/common.sh
OUT=$RT/weaker_150iters
run="$RUNS/weaker_150iters"
if ! rt_have_ckpt "$run"; then
    NUM_ITERS=150 RT_SEED=42 rt_train "$run" > "$OUT/train.log" 2>&1 || { tail -n 40 "$OUT/train.log"; exit 1; }
fi
rt_eval_both weaker_150 "$run" "$OUT"
