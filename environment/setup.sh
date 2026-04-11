#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"

uv pip install --system \
    torch==2.5.1 \
    torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu121

uv pip install --system \
    gsplat \
    pycolmap \
    lpips \
    numpy \
    scipy \
    scikit-image \
    Pillow \
    imageio

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import gsplat; print('gsplat OK')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import numpy, scipy, skimage, PIL; print('science OK')"

rm -rf "$UV_CACHE_DIR"

echo "=== Setup complete ==="
