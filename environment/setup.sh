#!/bin/bash
# Install Python packages into the container overlay.
# Run by the system inside the container with a persistent overlay.
# All pip installs go HERE, NOT in container.def.

set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# PyTorch with CUDA 12.1
echo "[1/5] Installing PyTorch..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Core 3DGS library
echo "[2/5] Installing gsplat..."
uv pip install --system gsplat

# LPIPS + pycolmap
echo "[3/5] Installing lpips + pycolmap..."
uv pip install --system lpips pycolmap imageio exif

# Scientific computing
echo "[4/5] Installing scientific packages..."
uv pip install --system numpy pillow opencv-python-headless scipy plyfile jaxtyping rich tqdm scikit-learn

# Optional: transformers
echo "[5/5] Installing transformers..."
uv pip install --system transformers accelerate || true

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import lpips; print('lpips ok')"
python3 -c "import pycolmap; print('pycolmap ok')"
