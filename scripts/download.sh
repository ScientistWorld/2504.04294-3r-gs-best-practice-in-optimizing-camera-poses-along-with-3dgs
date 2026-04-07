#!/bin/bash
# Pre-download all wheel files to /tmp/claude-code-tmp/wheels.
# /tmp/claude-code-tmp is bind-mounted in the build (from gpfs).
# This runs on the login node before submitting the GPU job.
set -e
cd /home/user

WHEELS_DIR="/tmp/claude-code-tmp/wheels"
mkdir -p "$WHEELS_DIR"

echo "=== Pre-downloading wheel files for 3R-GS ==="
echo "Wheels dir: $WHEELS_DIR"
echo "Start time: $(date)"

# PyTorch (~700MB) - largest package
echo "[1/4] Downloading PyTorch (~700MB)..."
python3 -m pip download --no-deps --no-cache-dir \
    torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/cu121 \
    -d "$WHEELS_DIR/torch" 2>&1 | tail -3

# gsplat
echo "[2/4] Downloading gsplat..."
python3 -m pip download --no-deps --no-cache-dir gsplat -d "$WHEELS_DIR/gsplat" 2>&1 | tail -3

# lpips + pycolmap
echo "[3/4] Downloading lpips + pycolmap..."
python3 -m pip download --no-deps --no-cache-dir lpips pycolmap imageio exif -d "$WHEELS_DIR/colmap" 2>&1 | tail -3

# Scientific packages
echo "[4/4] Downloading scientific packages..."
python3 -m pip download --no-deps --no-cache-dir \
    numpy pillow opencv-python-headless scipy plyfile jaxtyping rich tqdm scikit-learn \
    -d "$WHEELS_DIR/sci" 2>&1 | tail -3

echo ""
echo "=== Wheel download complete ==="
echo "End time: $(date)"
du -sh "$WHEELS_DIR" 2>/dev/null
for d in "$WHEELS_DIR"/*/; do
    [ -d "$d" ] && echo "  $(basename $d): $(ls $d/*.whl 2>/dev/null | wc -l) wheels ($(du -sh $d 2>/dev/null | cut -f1))"
done
