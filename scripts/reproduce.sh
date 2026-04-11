#!/bin/bash
# End-to-end reproduction on a prepared scene.

set -euo pipefail

cd /home/user

SCENE_NAME="${1:-bicycle}"
PREPARED_SCENE="/home/user/data/3rgs_prepared/${SCENE_NAME}_factor4_seed0"
BASELINE_DIR="/home/user/checkpoints/${SCENE_NAME}_baseline"
METHOD_DIR="/home/user/checkpoints/${SCENE_NAME}_3rgs"
EXPERIMENT_NAME="mipnerf360_${SCENE_NAME}_perturbed_core"

if [ ! -f "$PREPARED_SCENE/camera_params.json" ]; then
    echo "Prepared scene not found: $PREPARED_SCENE"
    echo "Run scripts/download.sh or data/prepare_pseudo_mast3r.py first."
    exit 1
fi

bash scripts/baseline.sh "$PREPARED_SCENE" "$BASELINE_DIR"
bash scripts/method.sh "$PREPARED_SCENE" "$METHOD_DIR"

BASELINE_CKPT=$(ls -t "$BASELINE_DIR"/checkpoints/*.pth | head -1)
METHOD_CKPT=$(ls -t "$METHOD_DIR"/checkpoints/*.pth | head -1)

bash scripts/evaluate.sh "$EXPERIMENT_NAME" "baseline_direct_pose" "$BASELINE_CKPT" "$PREPARED_SCENE"
bash scripts/evaluate.sh "$EXPERIMENT_NAME" "our_method" "$METHOD_CKPT" "$PREPARED_SCENE"
