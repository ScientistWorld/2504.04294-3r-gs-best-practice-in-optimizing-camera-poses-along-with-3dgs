#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/home/user/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "$CUDA_HOME/bin/nvcc" ] && [ -d /usr/local/cuda-12.1 ]; then
    export CUDA_HOME=/usr/local/cuda-12.1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# Keep the base image small and install Python packages here. We install
# PyTorch from the official cu121 wheel index and build gsplat from the local
# source tree so the CUDA extension exists before jobs start.
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --break-system-packages uv
fi

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 \
    torchvision==0.20.1

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    /home/user/gsplat_repo \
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

echo "CUDA_HOME=$CUDA_HOME"
which nvcc
nvcc --version | head -n 1
python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import torchvision; print(f'torchvision {torchvision.__version__}')"
python3 -c "import gsplat; print('gsplat OK')"
python3 -c "import gsplat.csrc; print('gsplat.csrc OK')"
python3 - <<'PY'
import torch.utils.cpp_extension as jit
print(f'find_cuda_home={jit._find_cuda_home()}')
PY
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
