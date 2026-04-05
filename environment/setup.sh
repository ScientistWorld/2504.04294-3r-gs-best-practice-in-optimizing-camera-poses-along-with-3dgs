#!/bin/bash
# Install Python packages for 3R-GS.
# Fix: Use /tmp/uv_cache instead of /scratch (read-only filesystem)

set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# Force UV cache to writable /tmp
export UV_CACHE_DIR="/tmp/uv_cache"
export UV_LINK_MODE=copy

# Install PyTorch
echo "[1/5] Installing PyTorch..."
python3 -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install gsplat
echo "[2/5] Installing gsplat..."
python3 -m pip install --no-cache-dir gsplat

# Install LPIPS + pycolmap
echo "[3/5] Installing lpips + pycolmap..."
python3 -m pip install --no-cache-dir lpips pycolmap imageio exif

# Install scientific packages
echo "[4/5] Installing scientific packages..."
python3 -m pip install --no-cache-dir numpy pillow opencv-python-headless scipy plyfile jaxtyping rich tqdm scikit-learn

# Optional: transformers (skip for baseline to save time)
echo "[5/5] Installing transformers (optional)..."
python3 -m pip install --no-cache-dir transformers accelerate || true

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
