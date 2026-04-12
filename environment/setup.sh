#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/home/user/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"

# Keep the base image as small as possible and install the Python/CUDA stack
# here. The job runtime builds gsplat from the local source tree after
# reconstructing a CUDA_HOME from the wheel-provided CUDA packages.
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --break-system-packages uv
fi

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 \
    torchvision==0.20.1

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    nvidia-cuda-nvcc-cu12==12.1.105 \
    ninja==1.11.1.3 \
    lpips==0.1.4 \
    jaxtyping==0.3.2 \
    packaging==24.2 \
    pycolmap==4.0.3 \
    rich==14.1.0 \
    typing_extensions==4.15.0 \
    numpy==2.1.3 \
    scipy==1.14.1 \
    Pillow==11.0.0 \
    imageio==2.37.3

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import torchvision; print(f'torchvision {torchvision.__version__}')"
python3 - <<'PY'
import pathlib
import nvidia.cuda_nvcc
import nvidia.cuda_runtime

nvcc_dir = pathlib.Path(nvidia.cuda_nvcc.__file__).resolve().parent
runtime_dir = pathlib.Path(nvidia.cuda_runtime.__file__).resolve().parent
print(f"cuda_nvcc_dir={nvcc_dir}")
print(f"cuda_runtime_dir={runtime_dir}")
PY
python3 -c "import packaging; print(f'packaging {packaging.__version__}')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import imageio, numpy, scipy, PIL; print('science OK')"

echo "=== Setup complete ==="
