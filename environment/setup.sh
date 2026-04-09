#!/bin/bash
# Minimal setup: install core packages for 3DGS training.
# Optimized to avoid timeout with local wheels.
set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# Configure pip for fast downloads
export PIP_NO_CACHE_DIR=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

# Check if local wheels are available
WHEELS_DIR="/home/user/wheels"
if [ -d "$WHEELS_DIR/torch" ] && [ -f "$WHEELS_DIR/torch/torch-2.5.1+cu121-cp312-cp312-linux_x86_64.whl" ]; then
    echo "[Using local wheels from $WHEELS_DIR]"
    USE_LOCAL_WHEELS=1
    ls -lh "$WHEELS_DIR"/*.whl 2>/dev/null | wc -l
else
    echo "[No local wheels found, will download from PyPI]"
    USE_LOCAL_WHEELS=0
fi

# Install PyTorch
echo "[1/3] Installing PyTorch..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    python3 -m pip install --no-deps "$WHEELS_DIR/torch"/*.whl
else
    python3 -m pip install --index-url https://pypi.org/simple/ --extra-index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121
fi

# Install gsplat
echo "[2/3] Installing gsplat..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    python3 -m pip install --no-deps "$WHEELS_DIR/gsplat"/*.whl
else
    python3 -m pip install gsplat==1.5.3
fi

# Essential scientific packages
echo "[3/3] Installing essential packages..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    for wheel in "$WHEELS_DIR"/sci/*.whl "$WHEELS_DIR"/colmap/*.whl; do
        [ -f "$wheel" ] && python3 -m pip install --no-deps "$wheel"
    done
else
    python3 -m pip install --index-url https://pypi.org/simple/ numpy pillow scipy plyfile rich tqdm scikit-learn jaxtyping
    python3 -m pip install --index-url https://pypi.org/simple/ lpips imageio exif
fi

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}, cuda: {torch.cuda.is_available()}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
