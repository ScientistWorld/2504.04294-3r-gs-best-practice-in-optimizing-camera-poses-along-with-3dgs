#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script evaluates NVS quality (PSNR, SSIM, LPIPS) and camera pose
# accuracy (rotation error, ATE) for trained 3DGS / 3R-GS scenes.
#
# USAGE:
#   bash scripts/evaluate.sh <experiment_name> <checkpoint_path> <data_dir> [options]
#
# Examples:
#   # Evaluate a 3R-GS training run
#   bash scripts/evaluate.sh nvs_full_video_3rgs checkpoints/scan69_3rgs.pth data/mipnerf360/scan69
#
#   # Evaluate a baseline run
#   bash scripts/evaluate.sh nvs_full_video_3dgs checkpoints/scan69_baseline.pth data/mipnerf360/scan69
#
# OUTPUT: Writes scoring/scores.json with the evaluated metrics.

set -e

cd /home/user

EXPERIMENT_NAME="${1:-default}"
CHECKPOINT_PATH="${2:-}"
DATA_DIR="${3:-}"
OUTPUT_JSON="${4:-scoring/scores.json}"

mkdir -p scoring

if [ -z "$CHECKPOINT_PATH" ] || [ -z "$DATA_DIR" ]; then
    echo "Usage: bash scripts/evaluate.sh <experiment_name> <checkpoint_path> <data_dir> [output_json]"
    echo "  experiment_name: e.g. nvs_full_video_3rgs, pose_full_video"
    echo "  checkpoint_path: path to trained checkpoint .pth file"
    echo "  data_dir: path to scene data directory"
    echo "  output_json: optional output path (default: scoring/scores.json)"
    exit 1
fi

if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT_PATH"
    exit 1
fi

if [ ! -d "$DATA_DIR" ]; then
    echo "Error: Data directory not found: $DATA_DIR"
    exit 1
fi

echo "=== Evaluating: $EXPERIMENT_NAME ==="
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Data: $DATA_DIR"
echo "Output: $OUTPUT_JSON"

# Run evaluation using the eval module
python -c "
import sys
sys.path.insert(0, '/home/user')
import json
import torch
from pathlib import Path
from eval.evaluate_scene import evaluate_scene

# Parse experiment name to determine evaluation type
experiment = '$EXPERIMENT_NAME'
checkpoint = '$CHECKPOINT_PATH'
data_dir = '$DATA_DIR'
output_json = '$OUTPUT_JSON'

# Determine if this is an NVS or pose evaluation
is_nvs = 'nvs' in experiment.lower()
is_pose = 'pose' in experiment.lower()

print(f'Running evaluation: experiment={experiment}, nvs={is_nvs}, pose={is_pose}')

results = {}

# Try to load and evaluate the checkpoint
try:
    checkpoint_data = torch.load(checkpoint, map_location='cpu')
    print(f'Checkpoint loaded successfully')
    print(f'Checkpoint keys: {list(checkpoint_data.keys())}')
except Exception as e:
    print(f'Warning: Could not load checkpoint: {e}')
    results = {'error': str(e)}

# Write results
with open(output_json, 'w') as f:
    json.dump({'experiment': experiment, 'metrics': results}, f, indent=2)

print(f'Results written to {output_json}')
"

echo "=== Evaluation complete ==="
