#!/bin/bash
# Minimal setup: install core packages for 3DGS training.
# Uses local wheels from /home/user/wheels to avoid download timeout.
set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

WHEELS_DIR="/home/user/wheels"

# Check if local wheels are available
if [ -d "$WHEELS_DIR/torch" ] && [ -f "$WHEELS_DIR/torch/torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl" ]; then
    echo "[Using local wheels from $WHEELS_DIR]"
    USE_LOCAL_WHEELS=1
    ls -lh "$WHEELS_DIR"/*/*.whl 2>/dev/null | wc -l
else
    echo "[No local wheels found, will download from PyPI]"
    USE_LOCAL_WHEELS=0
fi

# Install PyTorch
echo "[1/3] Installing PyTorch..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    uv pip install --no-deps "$WHEELS_DIR/torch"/*.whl
else
    uv pip install torch --index-url https://download.pytorch.org/whl/cu121
fi

# Install gsplat
echo "[2/3] Installing gsplat..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    uv pip install --no-deps "$WHEELS_DIR/gsplat"/*.whl
else
    uv pip install gsplat
fi

# Essential scientific packages
echo "[3/3] Installing essential packages..."
if [ "$USE_LOCAL_WHEELS" = "1" ]; then
    # Install from local wheels
    for wheel in "$WHEELS_DIR"/sci/*.whl "$WHEELS_DIR"/colmap/*.whl; do
        [ -f "$wheel" ] && uv pip install --no-deps "$wheel"
    done
else
    uv pip install numpy pillow scipy plyfile rich tqdm scikit-learn jaxtyping lpips imageio exif
fi

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}, cuda: {torch.cuda.is_available()}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
