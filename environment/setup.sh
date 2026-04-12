#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    if [ -x /usr/local/bin/python3 ]; then
        PYTHON_BIN=/usr/local/bin/python3
    elif [ -x /usr/bin/python3 ]; then
        PYTHON_BIN=/usr/bin/python3
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi
export PYTHON_BIN

echo "Python version: $("$PYTHON_BIN" --version)"

export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"

# Keep the base image as small as possible and install the Python/CUDA stack
# here. The job runtime builds gsplat from the local source tree after
# reconstructing a CUDA_HOME from the wheel-provided CUDA packages.
if ! command -v uv >/dev/null 2>&1; then
    "$PYTHON_BIN" -m pip install --break-system-packages uv
fi

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 \
    torchvision==0.20.1

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    nvidia-cuda-nvcc-cu12==12.1.105 \
    nvidia-cuda-runtime-cu12==12.1.105 \
    ninja==1.11.1.3 \
    lpips==0.1.4 \
    jaxtyping==0.2.29 \
    packaging==24.2 \
    pycolmap==4.0.3 \
    rich==14.1.0 \
    typing_extensions==4.15.0 \
    numpy==1.26.4 \
    scipy==1.11.4 \
    Pillow==11.0.0 \
    imageio==2.37.3 \
    imageio-ffmpeg==0.6.0 \
    matplotlib==3.9.2 \
    opencv-python==4.10.0.84 \
    pyyaml==6.0.2 \
    scikit-learn==1.5.2 \
    tensorboard==2.18.0 \
    tensorly==0.9.0 \
    tqdm==4.66.5 \
    tyro==0.8.8 \
    kornia==0.7.4 \
    plyfile==1.1 \
    easydict==1.13 \
    plotly==5.24.1 \
    evo==1.31.1 \
    viser==0.2.23 \
    nerfview==0.0.2 \
    "torchmetrics[image]==1.6.0"

env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    git+https://github.com/rahul-goel/fused-ssim@1272e21a282342e89537159e4bad508b19b34157

"$PYTHON_BIN" -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
"$PYTHON_BIN" -c "import torchvision; print(f'torchvision {torchvision.__version__}')"
"$PYTHON_BIN" - <<'PY'
import pathlib
import nvidia.cuda_nvcc
import nvidia.cuda_runtime

nvcc_dir = pathlib.Path(nvidia.cuda_nvcc.__file__).resolve().parent
runtime_dir = pathlib.Path(nvidia.cuda_runtime.__file__).resolve().parent
print(f"cuda_nvcc_dir={nvcc_dir}")
print(f"cuda_runtime_dir={runtime_dir}")
PY
"$PYTHON_BIN" -c "import packaging; print(f'packaging {packaging.__version__}')"
"$PYTHON_BIN" -c "import pycolmap; print('pycolmap OK')"
"$PYTHON_BIN" -c "import lpips; print('lpips OK')"
"$PYTHON_BIN" -c "import cv2, kornia, matplotlib, nerfview, tensorboard, tensorly, torchmetrics, tqdm, tyro, viser, yaml; print('official deps OK')"
"$PYTHON_BIN" -c "import evo, plotly, sklearn; print('eval deps OK')"
"$PYTHON_BIN" -c "import imageio, numpy, scipy, PIL; print('science OK')"

echo "=== Setup complete ==="
