#!/bin/bash
# Idempotent setup: skip packages that are already installed.
# This allows resuming from partial previous installations.
set -e

echo "=== 3R-GS Environment Setup ==="
echo "Start time: $(date)"

# Check if packages are already installed and skip if so
if python3 -c "import torch; print(f'torch {torch.__version__}')" 2>/dev/null; then
    echo "[SKIP] PyTorch already installed"
else
    echo "[1/3] Installing PyTorch..."
    uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cu121
fi

if python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')" 2>/dev/null; then
    echo "[SKIP] gsplat already installed"
else
    echo "[2/3] Installing gsplat..."
    uv pip install --system gsplat
fi

if python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null; then
    echo "[SKIP] numpy already installed"
else
    echo "[3/3] Installing scientific packages..."
    uv pip install --system numpy pillow scipy plyfile rich tqdm scikit-learn 2>/dev/null || true
fi

# Optional packages (non-blocking)
for pkg in lpips; do
    if python3 -c "import $pkg" 2>/dev/null; then
        echo "[SKIP] $pkg already installed"
    else
        uv pip install --system "$pkg" 2>/dev/null || true
    fi
done

echo ""
echo "=== Setup complete ==="
echo "End time: $(date)"

# Verify critical packages
python3 -c "import torch; print(f'torch {torch.__version__}')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
