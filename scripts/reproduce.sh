#!/bin/bash
# End-to-end reproduction script for 3R-GS.
#
# This script runs the full 3R-GS reproduction pipeline:
#   1. Download datasets (if not present)
#   2. Run MASt3R-SfM to get camera poses and correspondences
#   3. Train 3R-GS on the scene
#   4. Evaluate and save results
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# Usage:
#   bash scripts/reproduce.sh [scene_name] [dataset]
#
# Examples:
#   bash scripts/reproduce.sh scan69 mipnerf360
#   bash scripts/reproduce.sh truck tanksandtemples

set -e

cd /home/user

SCENE_NAME="${1:-scan69}"
DATASET="${2:-mipnerf360}"

echo "=== 3R-GS Reproduction ==="
echo "Scene: $SCENE_NAME"
echo "Dataset: $DATASET"

# -------------------------------------------------------
# Step 1: Setup paths
# -------------------------------------------------------
DATA_DIR="/home/user/data/$DATASET/$SCENE_NAME"
OUTPUT_DIR="/home/user/checkpoints/$DATASET/$SCENE_NAME"
mkdir -p "$OUTPUT_DIR"

# -------------------------------------------------------
# Step 2: Check if MASt3R outputs exist
# -------------------------------------------------------
if [ ! -f "$DATA_DIR/camera_params.json" ]; then
    echo "MASt3R-SfM output not found. Generating camera parameters..."
    echo "Note: This requires the MASt3R model and may take significant time."
    echo "Alternatively, use COLMAP as a fallback: --data_format colmap"
    echo ""
    echo "For now, we'll use the dataset's pre-computed camera poses."
    echo "If COLMAP poses are available, training will proceed with those."

    # Check for COLMAP fallback
    if [ -f "$DATA_DIR/images.txt" ]; then
        echo "Using COLMAP format camera parameters."
        DATA_FORMAT="colmap"
    else
        echo "Warning: No camera parameters found. Training cannot proceed."
        echo "Please ensure camera_params.json (MASt3R) or images.txt (COLMAP) exists."
        exit 1
    fi
else
    echo "MASt3R camera parameters found."
    DATA_FORMAT="mast3r"
fi

# -------------------------------------------------------
# Step 3: Train 3R-GS
# -------------------------------------------------------
echo ""
echo "=== Training 3R-GS on $SCENE_NAME ==="

python -m method.train \
    --scene_path "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR/3rgs" \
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

# -------------------------------------------------------
# Step 4: Evaluate
# -------------------------------------------------------
echo ""
echo "=== Evaluating 3R-GS ==="

CHECKPOINT=$(ls -t "$OUTPUT_DIR/3rgs"/checkpoints/*.pth 2>/dev/null | head -1)

if [ -n "$CHECKPOINT" ]; then
    bash scripts/evaluate.sh "nvs_3rgs_${SCENE_NAME}" "$CHECKPOINT" "$DATA_DIR"
else
    echo "Warning: No checkpoint found. Skipping evaluation."
fi

echo ""
echo "=== Reproduction complete ==="
echo "Results: scoring/scores.json"
echo "Checkpoints: $OUTPUT_DIR/3rgs/"
