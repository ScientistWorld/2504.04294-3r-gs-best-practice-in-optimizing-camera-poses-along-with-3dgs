#!/bin/bash
# End-to-end reproduction of mipnerf360_bicycle_core (run inside the job
# container, after scripts/download.sh has prepared the data):
#   1. train the reproduced method -> checkpoints/3rgs/export.pt
#   2. train the paper's baseline  -> checkpoints/3dgs_mast3r/export.pt
#      (each alone on GPU 0; a run whose export.pt exists is skipped)
#   3. score every method under checkpoints/ on both slices
#      (scoring/scores_train.json, scoring/scores_test.json, scoring/scores.json).
set -euo pipefail
cd /home/user

# Builds / checks the gsplat CUDA backend once (JIT, cached under tmp/).
source /home/user/scripts/ensure_gsplat_cuda.sh

train_once() {  # <script> <output_dir>
    local script="$1" out="$2"
    if [ -f "$out/export.pt" ]; then
        echo "[reproduce] $out/export.pt exists, skipping training"
        return 0
    fi
    rm -rf "$out"
    OUTPUT_DIR="$out" GPU_INDEX=0 bash "/home/user/scripts/$script"
}

train_once method.sh /home/user/checkpoints/3rgs
train_once baseline.sh /home/user/checkpoints/3dgs_mast3r

bash /home/user/scripts/evaluate.sh
