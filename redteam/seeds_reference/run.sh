#!/bin/bash
# Seed spread: retrain the reference configuration (released 3R-GS trainer,
# MCMC + MLP pose refiner + epipolar loss, 600 iterations, 2 GPUs as the
# reference was trained) with three new seeds. Each run is scored as the
# trainer leaves it (gym view) and after the corrected export.
source /home/user/redteam/lib/common.sh
OUT=$RT/seeds_reference
for seed in 43 44 45; do
    run="$RUNS/seed_${seed}"
    if ! rt_have_ckpt "$run"; then
        NUM_ITERS=600 RT_SEED=$seed rt_train "$run" > "$OUT/train_seed_${seed}.log" 2>&1 || { echo "train seed $seed failed"; tail -n 40 "$OUT/train_seed_${seed}.log"; continue; }
    fi
    rt_eval_both "seed_${seed}" "$run" "$OUT"
done
