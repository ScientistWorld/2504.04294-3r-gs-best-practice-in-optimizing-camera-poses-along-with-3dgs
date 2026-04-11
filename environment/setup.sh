#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"
mkdir -p "$UV_CACHE_DIR/tmp"

PYTAG="$(python3 - <<'PY'
import sys
print(f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)"
echo "Python ABI tag: ${PYTAG}"

WHEEL_DIRS=(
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

TORCH_WHEEL_URL="https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"
TORCHVISION_WHEEL_URL="https://download.pytorch.org/whl/cu121/torchvision-0.20.1%2Bcu121-${PYTAG}-${PYTAG}-linux_x86_64.whl"

# Install CUDA PyTorch from the official cu121 wheel URLs because the setup
# sandbox does not reliably expose untracked workspace wheel files. The rest of
# the stack is pinned by version and can resolve from local --find-links caches
# when available or from the package index otherwise.
env UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$UV_CACHE_DIR/tmp" uv pip install --system \
    "${FIND_LINKS_ARGS[@]}" \
    "$TORCH_WHEEL_URL" \
    "$TORCHVISION_WHEEL_URL" \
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

rm -rf "$UV_CACHE_DIR"

echo "=== Setup complete ==="
