#!/bin/bash
# Ensure gsplat resolves to a CUDA-enabled build inside the job environment.

set -euo pipefail

cd /home/user

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "$CUDA_HOME/bin/nvcc" ] && [ -d /usr/local/cuda-12.1 ]; then
    export CUDA_HOME=/usr/local/cuda-12.1
fi
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/home/user/tmp/uv-cache}"
export TMPDIR="${TMPDIR:-$UV_CACHE_DIR/tmp}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"

check_backend() {
python3 - <<'PY'
import os
import torch
import torch.utils.cpp_extension as jit
from gsplat.cuda._backend import _C

assert torch.cuda.is_available(), "Torch CUDA is unavailable"
assert jit._find_cuda_home(), f"CUDA toolkit not found (CUDA_HOME={os.environ.get('CUDA_HOME')})"
assert _C is not None, "gsplat CUDA backend failed to load"
assert hasattr(_C, "CameraModelType"), "gsplat CUDA backend is incomplete"
print(f"gsplat CUDA backend OK (CUDA_HOME={os.environ.get('CUDA_HOME')})")
PY
}

if check_backend; then
    exit 0
fi

echo "Rebuilding gsplat with CUDA support from /home/user/gsplat_repo"
env FORCE_CUDA=1 UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$TMPDIR" \
    uv pip install --system --force-reinstall --no-build-isolation \
    /home/user/gsplat_repo \
    packaging==24.2 \
    ninja==1.11.1.3

check_backend
