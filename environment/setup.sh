#!/bin/bash
# Install Python packages for 3R-GS.
# Fixed: Bypass pip cache to avoid read-only filesystem errors.
set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# Disable pip cache to avoid read-only filesystem issues
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_FIND_LINKS=0
export PIP_NO_WARN_SCRIPT_LOCATION=1

# Install PyTorch with CUDA 12.1 (use pip directly for better control)
echo "[1/4] Installing PyTorch..."
python3 -m pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install gsplat
echo "[2/4] Installing gsplat..."
python3 -m pip install --no-cache-dir gsplat

# Install LPIPS and pycolmap (data loading/evaluation)
echo "[3/4] Installing lpips + pycolmap..."
python3 -m pip install --no-cache-dir lpips pycolmap imageio exif

# Install scientific packages
echo "[4/4] Installing scientific packages..."
python3 -m pip install --no-cache-dir numpy pillow opencv-python-headless scipy plyfile jaxtyping rich tqdm scikit-learn

# Optional: transformers (for MASt3R - skip to save time)
echo "[5/4] Installing transformers..."
python3 -m pip install --no-cache-dir transformers accelerate 2>/dev/null || echo "  [SKIPPED - not needed for baseline]"

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
