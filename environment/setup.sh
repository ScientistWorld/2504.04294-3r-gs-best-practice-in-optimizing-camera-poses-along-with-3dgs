#!/bin/bash
# Setup script for 3R-GS - runs inside container after build
# Uses pre-downloaded local wheels for fast installation
set -e
echo "=== 3R-GS Setup ==="
echo "Start: $(date)"

# Try multiple possible wheel locations (in order of preference)
# 1. /tmp/claude-code-tmp/wheels (bind-mounted from host)
# 2. /home/user/wheels (workspace)
for WHEELS_DIR in "/tmp/claude-code-tmp/wheels" "/home/user/wheels"; do
    if [ -d "$WHEELS_DIR" ]; then
        echo "Using wheels from: $WHEELS_DIR"
        break
    fi
done

if [ ! -d "$WHEELS_DIR" ]; then
    echo "ERROR: Wheels directory not found"
    exit 1
fi

# Install PyTorch from local wheels
echo "[1/3] Installing PyTorch..."
if ls "$WHEELS_DIR/torch/"*.whl 1>/dev/null 2>&1; then
    python3 -m pip install --no-deps "$WHEELS_DIR/torch/"*.whl 2>&1 | tail -5
else
    echo "[torch] Wheels not found at $WHEELS_DIR/torch"
fi

# Install gsplat from local wheels
echo "[2/3] Installing gsplat..."
if ls "$WHEELS_DIR/gsplat/"*.whl 1>/dev/null 2>&1; then
    python3 -m pip install --no-deps "$WHEELS_DIR/gsplat/"*.whl 2>&1 | tail -3
else
    echo "[gsplat] Wheels not found"
fi

# Install scientific packages from local wheels
echo "[3/3] Installing scientific packages..."
for wheel in "$WHEELS_DIR/sci/"*.whl "$WHEELS_DIR/colmap/"*.whl; do
    [ -f "$wheel" ] && python3 -m pip install --no-deps "$wheel" 2>/dev/null && echo "  Installed: $(basename $wheel)" || true
done

echo ""
echo "=== Setup complete ==="
echo "End: $(date)"

# Verify
python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')" 2>/dev/null || echo "torch not installed"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null || echo "numpy not installed"
