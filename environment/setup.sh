#!/bin/bash
# Setup script for 3R-GS - runs inside container overlay after build
# Uses pre-downloaded local wheels for fast installation
set -e
echo "=== 3R-GS Setup ==="
echo "Start: $(date)"

# Wheels are in /home/user/wheels (bind-mounted from workspace)
WHEELS_DIR="/home/user/wheels"
if [ ! -d "$WHEELS_DIR" ]; then
    echo "ERROR: Wheels directory not found: $WHEELS_DIR"
    exit 1
fi

echo "Using wheels from: $WHEELS_DIR"

# Install PyTorch from local wheels
echo "[1/4] Installing PyTorch..."
if ls "$WHEELS_DIR/torch/"*.whl 1>/dev/null 2>&1; then
    for whl in "$WHEELS_DIR/torch/"*.whl; do
        python3 -m pip install --no-deps "$whl" 2>&1 | tail -2
    done
    echo "  PyTorch installed"
else
    echo "ERROR: PyTorch wheels not found at $WHEELS_DIR/torch"
    exit 1
fi

# Install gsplat from local wheels
echo "[2/4] Installing gsplat..."
if ls "$WHEELS_DIR/gsplat/"*.whl 1>/dev/null 2>&1; then
    python3 -m pip install --no-deps "$WHEELS_DIR/gsplat/"*.whl 2>&1 | tail -2
    echo "  gsplat installed"
else
    echo "ERROR: gsplat wheel not found"
    exit 1
fi

# Install scientific packages
echo "[3/4] Installing scientific packages..."
for pkg in numpy opencv_python_headless pillow plyfile rich scikit_learn scipy tqdm jaxtyping; do
    whl=$(ls "$WHEELS_DIR/sci/"*"${pkg}"*.whl 2>/dev/null | head -1)
    if [ -n "$whl" ]; then
        python3 -m pip install --no-deps "$whl" 2>&1 | tail -1
    fi
done

# Install pycolmap and other packages
echo "[4/4] Installing pycolmap..."
for whl in "$WHEELS_DIR/colmap/"*.whl; do
    [ -f "$whl" ] || continue
    python3 -m pip install --no-deps "$whl" 2>&1 | tail -1 || true
done

echo ""
echo "=== Setup complete ==="
echo "End: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')" 2>/dev/null || echo "torch not installed"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null || echo "numpy not installed"
python3 -c "import PIL; print(f'Pillow {PIL.__version__}')" 2>/dev/null || echo "Pillow not installed"
