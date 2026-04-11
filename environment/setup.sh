#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/home/user/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"

PYTAG="$(python3 - <<'PY'
import sys
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)"
echo "Python ABI tag: ${PYTAG}"

WHEEL_DIRS=(
    /home/user/wheels/torch
    /home/user/wheels/gsplat
    /home/user/wheels/colmap
    /home/user/wheels/lpips
    /home/user/wheels/sci
)

FIND_LINKS_ARGS=()
for wheel_dir in "${WHEEL_DIRS[@]}"; do
    if [ -d "$wheel_dir" ]; then
        FIND_LINKS_ARGS+=(--find-links "$wheel_dir")
    fi
done

TORCH_WHEEL_PATH="/home/user/wheels/torch/torch-2.5.1+cu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"
TORCHVISION_WHEEL_PATH="/home/user/wheels/torch/torchvision-0.20.1+cu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"
PYCOLMAP_WHEEL_PATH="/home/user/wheels/colmap/pycolmap-4.0.3-${PYTAG}-${PYTAG}-manylinux_2_28_x86_64.whl"
NUMPY_WHEEL_PATH="/home/user/wheels/sci/numpy-2.1.3-${PYTAG}-${PYTAG}-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
SCIPY_WHEEL_PATH="/home/user/wheels/sci/scipy-1.14.1-${PYTAG}-${PYTAG}-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
PILLOW_WHEEL_PATH="/home/user/wheels/sci/pillow-11.0.0-${PYTAG}-${PYTAG}-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
IMAGEIO_WHEEL_PATH="/home/user/wheels/colmap/imageio-2.37.3-py3-none-any.whl"
LPIPS_WHEEL_PATH="/home/user/wheels/lpips/lpips-0.1.4-py3-none-any.whl"
GSPLAT_WHEEL_PATH="/home/user/wheels/gsplat/gsplat-1.5.3-py3-none-any.whl"
PACKAGING_WHEEL_PATH="/home/user/wheels/sci/packaging-24.2-py3-none-any.whl"

REQUIRED_WHEELS=(
    "$TORCH_WHEEL_PATH"
    "$TORCHVISION_WHEEL_PATH"
    "$PYCOLMAP_WHEEL_PATH"
    "$NUMPY_WHEEL_PATH"
    "$SCIPY_WHEEL_PATH"
    "$PILLOW_WHEEL_PATH"
    "$IMAGEIO_WHEEL_PATH"
    "$LPIPS_WHEEL_PATH"
    "$GSPLAT_WHEEL_PATH"
    "$PACKAGING_WHEEL_PATH"
)

for wheel_path in "${REQUIRED_WHEELS[@]}"; do
    if [ ! -f "$wheel_path" ]; then
        echo "Missing required local wheel: $wheel_path" >&2
        exit 1
    fi
done

# Install the runtime stack entirely from local wheels. That removes network
# variability from setup on the scheduler and avoids repeated long PyTorch
# downloads during environment retries.
env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    --no-index \
    "${FIND_LINKS_ARGS[@]}" \
    "$TORCH_WHEEL_PATH" \
    "$TORCHVISION_WHEEL_PATH" \
    "$GSPLAT_WHEEL_PATH" \
    "$LPIPS_WHEEL_PATH" \
    "$PACKAGING_WHEEL_PATH" \
    "$PYCOLMAP_WHEEL_PATH" \
    "$NUMPY_WHEEL_PATH" \
    "$SCIPY_WHEEL_PATH" \
    "$PILLOW_WHEEL_PATH" \
    "$IMAGEIO_WHEEL_PATH"

# The evaluator uses the in-repo PyTorch SSIM implementation, so scikit-image
# is not required in the runtime environment.

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import gsplat; print('gsplat OK')"
python3 -c "import packaging; print(f'packaging {packaging.__version__}')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import imageio, numpy, scipy, PIL; print('science OK')"

echo "=== Setup complete ==="
