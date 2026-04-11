#!/bin/bash
# Python package installation for the 3R-GS environment.
set -euo pipefail

echo "=== 3R-GS setup ==="
echo "Python version: $(python3 --version)"

export UV_CACHE_DIR=/tmp/uv-cache
mkdir -p "$UV_CACHE_DIR"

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

pick_wheel() {
    local pattern="$1"
    shopt -s nullglob
    local matches=($pattern)
    shopt -u nullglob
    if [ ${#matches[@]} -eq 0 ]; then
        echo "Missing required wheel matching pattern: $pattern" >&2
        exit 1
    fi
    printf '%s\n' "${matches[@]}" | sort | tail -n1
}

TORCH_WHEEL="$(pick_wheel "/home/user/wheels/torch/torch-2.5.1+cu121-${PYTAG}-${PYTAG}-linux_x86_64.whl")"
TORCHVISION_WHEEL="$(pick_wheel "/home/user/wheels/torch/torchvision-0.20.1+cu121-${PYTAG}-${PYTAG}-linux_x86_64.whl")"
PYCOLMAP_WHEEL="$(pick_wheel "/home/user/wheels/colmap/pycolmap-4.0.3-${PYTAG}-${PYTAG}-manylinux*.whl")"
NUMPY_WHEEL="$(pick_wheel "/home/user/wheels/sci/numpy-*-${PYTAG}-${PYTAG}-manylinux*.whl")"
SCIPY_WHEEL="$(pick_wheel "/home/user/wheels/sci/scipy-*-${PYTAG}-${PYTAG}-manylinux*.whl")"
PILLOW_WHEEL="$(pick_wheel "/home/user/wheels/sci/pillow-*-${PYTAG}-${PYTAG}-manylinux*.whl")"

# Install the heaviest packages from local wheel caches first to avoid long
# network downloads during the scheduler's environment phase. Missing
# transitive dependencies can still resolve from indexes if needed.
uv pip install --system \
    "${FIND_LINKS_ARGS[@]}" \
    "$TORCH_WHEEL" \
    "$TORCHVISION_WHEEL" \
    /home/user/wheels/gsplat/gsplat-1.5.3-py3-none-any.whl \
    "$PYCOLMAP_WHEEL" \
    /home/user/wheels/lpips/lpips-0.1.4-py3-none-any.whl \
    "$NUMPY_WHEEL" \
    "$SCIPY_WHEEL" \
    "$PILLOW_WHEEL" \
    /home/user/wheels/colmap/imageio-2.37.3-py3-none-any.whl

# The evaluator uses the in-repo PyTorch SSIM implementation, so scikit-image
# is not required in the runtime environment.

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')"
python3 -c "import gsplat; print('gsplat OK')"
python3 -c "import pycolmap; print('pycolmap OK')"
python3 -c "import lpips; print('lpips OK')"
python3 -c "import imageio, numpy, scipy, PIL; print('science OK')"

rm -rf "$UV_CACHE_DIR"

echo "=== Setup complete ==="
