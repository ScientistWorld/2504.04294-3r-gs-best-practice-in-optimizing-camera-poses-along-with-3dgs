#!/bin/bash
# Setup script for 3R-GS - runs inside container overlay after build
# Uses pre-downloaded local wheels for fast installation
set -e
echo "=== 3R-GS Setup ==="
echo "Start: $(date)"

WHEELS_DIR="/home/user/wheels"
if [ ! -d "$WHEELS_DIR" ]; then
    echo "ERROR: Wheels directory not found: $WHEELS_DIR"
    exit 1
fi

echo "Using wheels from: $WHEELS_DIR"

# Ensure Python 3.12 is the default
if command -v python3.12 &> /dev/null; then
    ln -sf /usr/bin/python3.12 /usr/local/bin/python3 2>/dev/null || true
fi

echo "Python version: $(python3 --version)"

# Install PyTorch from local wheels
echo "[1/5] Installing PyTorch..."
for whl in "$WHEELS_DIR/torch/"*.whl; do
    [ -f "$whl" ] || continue
    python3 -m pip install --no-deps "$whl" 2>&1 | tail -2
done
echo "  PyTorch: $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'FAILED')"

# Install gsplat from local wheel
echo "[2/5] Installing gsplat..."
if ls "$WHEELS_DIR/gsplat/"*.whl 1>/dev/null 2>&1; then
    python3 -m pip install --no-deps "$WHEELS_DIR/gsplat/"*.whl 2>&1 | tail -2
    echo "  gsplat: $(python3 -c 'import gsplat; print("OK")' 2>/dev/null || echo 'FAILED')"
fi

# Install scientific packages
echo "[3/5] Installing scientific packages..."
for pkg_dir in sci; do
    if [ -d "$WHEELS_DIR/$pkg_dir" ]; then
        for whl in "$WHEELS_DIR/$pkg_dir"/*.whl; do
            [ -f "$whl" ] || continue
            python3 -m pip install --no-deps "$whl" 2>/dev/null || true
        done
    fi
done

# Install pycolmap and remaining packages
echo "[4/5] Installing pycolmap..."
for whl in "$WHEELS_DIR/colmap/"*.whl; do
    [ -f "$whl" ] || continue
    python3 -m pip install --no-deps "$whl" 2>&1 | tail -1 || true
done
echo "  pycolmap: $(python3 -c 'import pycolmap; print("OK")' 2>/dev/null || echo 'FAILED')"

echo "[5/5] Verification..."
python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')" 2>/dev/null || echo "torch not installed"
python3 -c "import gsplat; print('gsplat OK')" 2>/dev/null || echo "gsplat not installed"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null || echo "numpy not installed"
python3 -c "import PIL; print(f'Pillow {PIL.__version__}')" 2>/dev/null || echo "Pillow not installed"

echo ""
echo "=== Setup complete ==="
echo "End: $(date)"
