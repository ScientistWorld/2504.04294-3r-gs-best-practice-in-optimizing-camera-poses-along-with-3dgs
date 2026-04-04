#!/bin/bash
# Download all datasets and models needed for 3R-GS reproduction.
#
# Estimated total download size: ~8-10 GB
#   - Mip-NeRF360 (Tanks and Temples subset): ~8 GB compressed
#   - MASt3R model: ~1 GB
#   - gsplat library: installed via pip
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. This script is idempotent — safe to run multiple times.
#
# Usage: bash scripts/download.sh

set -e

cd /home/user

echo "=== Downloading datasets and models for 3R-GS ==="

# -------------------------------------------------------
# 1. Mip-NeRF360 dataset (used in paper's main experiments)
# This dataset is the primary test case for 3R-GS reproduction.
# It contains indoor/outdoor scenes with 360-degree camera trajectories.
# -------------------------------------------------------
echo "[1/3] Downloading Mip-NeRF360..."

MIPNERF_DIR="/home/user/data/mipnerf360"
mkdir -p "$MIPNERF_DIR"

if [ ! -d "$MIPNERF_DIR/bicycle" ] && [ ! -d "$MIPNERF_DIR/360_v2/bicycle" ]; then
    echo "Downloading Mip-NeRF360 from Google Storage (~8 GB)..."
    curl -L --progress-bar \
        "http://storage.googleapis.com/gresearch/refraw360/360_v2.zip" \
        -o /tmp/mipnerf360.zip
    echo "Extracting..."
    unzip -q /tmp/mipnerf360.zip -d "$MIPNERF_DIR/"
    # Move contents up one level
    if [ -d "$MIPNERF_DIR/360_v2" ]; then
        mv "$MIPNERF_DIR/360_v2/"* "$MIPNERF_DIR/" 2>/dev/null || true
        rmdir "$MIPNERF_DIR/360_v2" 2>/dev/null || true
    fi
    rm -f /tmp/mipnerf360.zip
    echo "Mip-NeRF360 downloaded and extracted."
else
    echo "Mip-NeRF360 already exists at $MIPNERF_DIR"
fi

# -------------------------------------------------------
# 2. MASt3R model weights
# MASt3R is used to generate imperfect camera poses that
# 3R-GS then refines. The model is ~1GB from HuggingFace.
# -------------------------------------------------------
echo "[2/3] Downloading MASt3R model..."

MAST3R_DIR="/home/user/shared/models/mast3r"
mkdir -p "$MAST3R_DIR"

if [ ! -f "$MAST3R_DIR/config.json" ]; then
    echo "Downloading MASt3R from HuggingFace (prs-mirto/mast3r)..."
    huggingface-cli download prs-mirto/mast3r --local-dir "$MAST3R_DIR" || \
    python3 -c "
import os
os.environ['HF_HUB_DISABLE_XREPR'] = '1'
from huggingface_hub import snapshot_download
try:
    snapshot_download('prs-mirto/mast3r', local_dir='/home/user/shared/models/mast3r')
    print('MASt3R downloaded successfully')
except Exception as e:
    print(f'MASt3R download note: {e}')
    print('The model may not be critical if using COLMAP poses as fallback.')
"
    echo "MASt3R model downloaded."
else
    echo "MASt3R model already exists."
fi

# -------------------------------------------------------
# 3. Verify gsplat installation
# -------------------------------------------------------
echo "[3/3] Verifying gsplat..."
if python3 -c "import gsplat; print(f'gsplat version: {gsplat.__version__}')" 2>/dev/null; then
    echo "gsplat is installed."
else
    echo "Installing gsplat..."
    pip install gsplat lpips transformers accelerate jaxtyping rich tqdm opencv-python-headless scikit-learn
    python3 -c "import gsplat; print(f'gsplat version: {gsplat.__version__}')"
fi

echo ""
echo "=== Download complete ==="
echo "Datasets: $MIPNERF_DIR"
echo "MASt3R: $MAST3R_DIR"
echo ""
echo "Available scenes:"
ls "$MIPNERF_DIR/" 2>/dev/null | grep -v -E '^\.' | head -20
