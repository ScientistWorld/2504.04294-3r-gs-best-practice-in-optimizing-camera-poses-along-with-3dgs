#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/home/user/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"

# PyTorch and torchvision are provided by the base container so setup only
# installs the smaller project-specific runtime dependencies.
env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    gsplat==1.5.3 \
    ninja==1.11.1.3 \
    lpips==0.1.4 \
    packaging==24.2 \
    pycolmap==4.0.3 \
    numpy==2.1.3 \
    scipy==1.14.1 \
    Pillow==11.0.0 \
    imageio==2.37.3

# The evaluator uses the in-repo PyTorch SSIM implementation, so scikit-image
# is not required in the runtime environment.

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import torchvision; print(f'torchvision {torchvision.__version__}')"
python3 -c "import gsplat; print('gsplat OK')"
python3 - <<'PY'
from gsplat.cuda._backend import _C

assert _C is not None, "gsplat CUDA backend failed to initialize"
print("gsplat CUDA backend OK")
PY
python3 -c "import packaging; print(f'packaging {packaging.__version__}')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import imageio, numpy, scipy, PIL; print('science OK')"

echo "=== Setup complete ==="
