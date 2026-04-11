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
TORCH_WHEEL_URL="https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"
TORCHVISION_WHEEL_URL="https://download.pytorch.org/whl/cu121/torchvision-0.20.1%2Bcu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"

if [ -f "$TORCH_WHEEL_PATH" ]; then
    TORCH_SPEC="$TORCH_WHEEL_PATH"
    echo "Using local torch wheel: $TORCH_WHEEL_PATH"
else
    TORCH_SPEC="$TORCH_WHEEL_URL"
    echo "Using remote torch wheel: $TORCH_WHEEL_URL"
fi

if [ -f "$TORCHVISION_WHEEL_PATH" ]; then
    TORCHVISION_SPEC="$TORCHVISION_WHEEL_PATH"
    echo "Using local torchvision wheel: $TORCHVISION_WHEEL_PATH"
else
    TORCHVISION_SPEC="$TORCHVISION_WHEEL_URL"
    echo "Using remote torchvision wheel: $TORCHVISION_WHEEL_URL"
fi

# Install CUDA PyTorch from the official cu121 wheel URLs because the setup
# sandbox did not reliably expose untracked workspace wheel files earlier. Now
# that the cp310 wheels are present under /home/user/wheels/torch, prefer them
# and keep a persistent uv cache in the workspace to avoid repeated downloads
# and extraction work on subsequent submissions. The rest of the stack is pinned
# by version and can resolve from local --find-links caches when available or
# from the package index otherwise.
env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    "${FIND_LINKS_ARGS[@]}" \
    "$TORCH_SPEC" \
    "$TORCHVISION_SPEC" \
    gsplat==1.5.3 \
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
python3 -c "import gsplat; print('gsplat OK')"
python3 -c "import packaging; print(f'packaging {packaging.__version__}')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import imageio, numpy, scipy, PIL; print('science OK')"

echo "=== Setup complete ==="
