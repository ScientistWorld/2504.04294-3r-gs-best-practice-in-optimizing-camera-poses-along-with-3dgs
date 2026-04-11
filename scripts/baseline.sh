#!/bin/bash
# Run the naive joint-optimization baseline from the paper on a prepared scene.

set -euo pipefail

cd /home/user

SCENE_PATH="${1:-/home/user/data/3rgs_prepared/bicycle_factor4_seed0}"
OUTPUT_DIR="${2:-/home/user/checkpoints/bicycle_baseline}"
NUM_ITERS="${NUM_ITERS:-3000}"
NUM_WORKERS="${NUM_WORKERS:-0}"
INIT_NUM_GAUSSIANS="${INIT_NUM_GAUSSIANS:-20000}"

mkdir -p "$OUTPUT_DIR"

python3 -m method.train \
    --scene_path "$SCENE_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --data_format mast3r \
    --pose_mode direct \
    --no_mcmc \
    --no_epipolar_loss \
    --num_iterations "$NUM_ITERS" \
    --num_workers "$NUM_WORKERS" \
    --init_num_gaussians "$INIT_NUM_GAUSSIANS" \
    --lambda_geo 0.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --device cuda \
    --log_every 100 \
    --save_every 1000 \
    --sh_degree 0
