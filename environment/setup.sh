#!/bin/bash
# Install Python packages into the container overlay (pre-created at expected path).
set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# Install packages in chunks for reliability
echo "[1/4] Installing PyTorch..."
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

echo "[2/4] Installing gsplat + lpips..."
uv pip install --system gsplat lpips

echo "[3/4] Installing pycolmap + scientific packages..."
uv pip install --system pycolmap imageio exif numpy pillow opencv-python-headless scipy plyfile jaxtyping rich tqdm scikit-learn || true

echo "[4/4] Installing transformers..."
uv pip install --system transformers accelerate || true

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify critical packages
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import lpips; print('lpips ok')"
python3 -c "import pycolmap; print('pycolmap ok')"
