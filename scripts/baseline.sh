#!/bin/bash
# Run the baseline method (3DGS with MASt3R-SfM poses) on a scene.
#
# This baseline uses gsplat's standard 3DGS with camera pose optimization,
# initialized from MASt3R-SfM camera poses. It is the comparison point
# used in the 3R-GS paper.
#
# USAGE:
#   bash scripts/baseline.sh <scene_path> <output_dir> [options]
#
# Example:
#   bash scripts/baseline.sh /home/user/data/mipnerf360/scan69 /home/user/checkpoints/scan69_baseline

set -e

cd /home/user

SCENE_PATH="${1:-/home/user/data/mipnerf360/scan69}"
OUTPUT_DIR="${2:-/home/user/checkpoints/baseline}"

mkdir -p "$OUTPUT_DIR"

echo "=== Running Baseline 3DGS ==="
echo "Scene: $SCENE_PATH"
echo "Output: $OUTPUT_DIR"

# Detect data format
if [ -f "$SCENE_PATH/camera_params.json" ]; then
    DATA_FORMAT="mast3r"
elif [ -f "$SCENE_PATH/images.txt" ]; then
    DATA_FORMAT="colmap"
else
    echo "Error: No camera parameters found in $SCENE_PATH"
    exit 1
fi

echo "Data format: $DATA_FORMAT"

# Baseline: standard 3DGS with camera pose optimization but NO MCMC, NO MLP refiner, NO epipolar loss
python -m method.train \
    --scene_path "$SCENE_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --data_format "$DATA_FORMAT" \
    --num_iterations 30000 \
    --lambda_geo 0.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --use_mcmc=false \
    --use_mlp_refiner=false \
    --use_epipolar_loss=false \
    --use_camera_opt \
    --device cuda

echo "Baseline training complete."
echo "Checkpoint: $OUTPUT_DIR/checkpoint_final.pth"
