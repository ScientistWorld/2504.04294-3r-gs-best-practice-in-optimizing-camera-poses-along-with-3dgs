#!/bin/bash
# Run the 3R-GS method on a scene.
#
# USAGE:
#   bash scripts/method.sh <scene_path> <output_dir> [options]
#
# Example:
#   bash scripts/method.sh /home/user/data/mipnerf360/scan69 /home/user/checkpoints/scan69_3rgs

set -e

cd /home/user

SCENE_PATH="${1:-/home/user/data/mipnerf360/scan69}"
OUTPUT_DIR="${2:-/home/user/checkpoints/3rgs}"

mkdir -p "$OUTPUT_DIR"

echo "=== Running 3R-GS ==="
echo "Scene: $SCENE_PATH"
echo "Output: $OUTPUT_DIR"

# Detect data format
if [ -f "$SCENE_PATH/camera_params.json" ]; then
    DATA_FORMAT="mast3r"
elif [ -f "$SCENE_PATH/images.txt" ]; then
    DATA_FORMAT="colmap"
else
    echo "Error: No camera parameters found in $SCENE_PATH"
    echo "Expected: camera_params.json (MASt3R) or images.txt (COLMAP)"
    exit 1
fi

echo "Data format: $DATA_FORMAT"

python -m method.train \
    --scene_path "$SCENE_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --data_format "$DATA_FORMAT" \
    --num_iterations 30000 \
    --lambda_geo 2.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --use_mcmc \
    --use_mlp_refiner \
    --use_epipolar_loss \
    --device cuda

echo "3R-GS training complete."
echo "Checkpoint: $OUTPUT_DIR/checkpoint_final.pth"
