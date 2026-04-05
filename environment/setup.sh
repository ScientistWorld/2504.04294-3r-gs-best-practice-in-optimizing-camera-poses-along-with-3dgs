#!/bin/bash
# Minimal setup: install only core packages needed for 3DGS training.
set -e

echo "=== 3R-GS Minimal Setup ==="
echo "Start time: $(date)"

# Install PyTorch first (largest, most critical)
echo "[1/3] Installing PyTorch (~2GB, may take 10-20 min)..."
uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install gsplat (required for 3DGS rasterization)
echo "[2/3] Installing gsplat..."
uv pip install --system gsplat

# Install remaining essentials in one command
echo "[3/3] Installing scientific/eval packages..."
uv pip install --system numpy pillow scipy plyfile rich tqdm scikit-learn lpips 2>/dev/null || true

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Quick verify
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
