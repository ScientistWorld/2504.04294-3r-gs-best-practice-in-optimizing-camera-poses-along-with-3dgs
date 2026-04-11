#!/bin/bash
# Paired baseline-vs-3R-GS job on a prepared perturbed-pose Mip-NeRF360 scene.

set -euo pipefail

cd /home/user

SCENE_NAME="bicycle"
if [ -d "/home/user/shared/datasets/mipnerf360/${SCENE_NAME}" ]; then
    SOURCE_SCENE="/home/user/shared/datasets/mipnerf360/${SCENE_NAME}"
else
    SOURCE_SCENE="/home/user/data/mipnerf360/${SCENE_NAME}"
fi
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline"
METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs"
SMOKE_BASELINE_DIR="/home/user/tmp/${SCENE_NAME}_baseline_smoke"
SMOKE_METHOD_DIR="/home/user/tmp/${SCENE_NAME}_3rgs_smoke"
EXPERIMENT_NAME="mipnerf360_${SCENE_NAME}_core"

echo "=== 3R-GS paired experiment ==="
date

python3 /home/user/data/prepare_pseudo_mast3r.py \
    --scene_dir "$SOURCE_SCENE" \
    --output_dir "$PREPARED_SCENE" \
    --factor 4 \
    --seed 0 \
    --rotation_noise_deg 3.0 \
    --translation_noise_std 0.02 \
    --min_pair_matches 24

rm -rf "$BASELINE_DIR" "$METHOD_DIR"
rm -rf "$SMOKE_BASELINE_DIR" "$SMOKE_METHOD_DIR"
rm -f /home/user/scoring/scores.json

SMOKE_ITERS="${SMOKE_ITERS:-2}"
export NUM_ITERS="${NUM_ITERS:-1500}"
export POSE_REFINE_STEPS="${POSE_REFINE_STEPS:-50}"

echo "=== Smoke test on prepared scene (${SMOKE_ITERS} iterations per method) ==="
NUM_ITERS="$SMOKE_ITERS" bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$SMOKE_BASELINE_DIR"
NUM_ITERS="$SMOKE_ITERS" bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$SMOKE_METHOD_DIR"

test -f "$SMOKE_BASELINE_DIR/checkpoints/checkpoint_final.pth"
test -f "$SMOKE_METHOD_DIR/checkpoints/checkpoint_final.pth"
rm -rf "$SMOKE_BASELINE_DIR" "$SMOKE_METHOD_DIR"

echo "=== Full paired run (${NUM_ITERS} iterations per method) ==="
bash /home/user/scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
bash /home/user/scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"

BASELINE_CKPT="$BASELINE_DIR/checkpoints/checkpoint_final.pth"
METHOD_CKPT="$METHOD_DIR/checkpoints/checkpoint_final.pth"

bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3dgs_mast3r" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash /home/user/scripts/evaluate.sh "$EXPERIMENT_NAME" "3rgs" "$METHOD_CKPT" "$PREPARED_SCENE"

python3 /home/user/validate.py --compare || true
