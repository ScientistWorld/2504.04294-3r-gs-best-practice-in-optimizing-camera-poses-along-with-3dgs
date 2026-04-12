#!/bin/bash
# Ensure gsplat resolves to a CUDA-enabled build inside the job environment.

set -euo pipefail

cd /home/user

export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export TMPDIR="${TMPDIR:-$UV_CACHE_DIR/tmp}"
mkdir -p "$UV_CACHE_DIR" "$TMPDIR"

python3 - <<'PY'
import importlib.util
import subprocess
import sys

required = {
    "packaging": "packaging==24.2",
    "typing_extensions": "typing_extensions==4.15.0",
}

missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call(
        [sys.executable, "-m", "uv", "pip", "install", "--system", *missing]
    )
PY

eval "$(
python3 - <<'PY'
import importlib
import pathlib

nvcc_mod = importlib.import_module("nvidia.cuda_nvcc")
runtime_mod = importlib.import_module("nvidia.cuda_runtime")
site_nvidia = pathlib.Path(nvcc_mod.__file__).resolve().parents[1]

lib_dirs = []
for child in sorted(site_nvidia.iterdir()):
    lib_dir = child / "lib"
    if lib_dir.is_dir():
        lib_dirs.append(str(lib_dir))

print(f'CUDA_NVCC_DIR="{pathlib.Path(nvcc_mod.__file__).resolve().parent}"')
print(f'CUDA_RUNTIME_DIR="{pathlib.Path(runtime_mod.__file__).resolve().parent}"')
print(f'CUDA_LIB_DIRS="{":".join(lib_dirs)}"')
PY
)"

CUDA_STAGING_ROOT="${CUDA_STAGING_ROOT:-/tmp/cuda-toolkit}"
mkdir -p "$CUDA_STAGING_ROOT"
ln -sfn "$CUDA_NVCC_DIR/bin" "$CUDA_STAGING_ROOT/bin"
ln -sfn "$CUDA_RUNTIME_DIR/include" "$CUDA_STAGING_ROOT/include"
ln -sfn "$CUDA_RUNTIME_DIR/lib" "$CUDA_STAGING_ROOT/lib64"

export CUDA_HOME="$CUDA_STAGING_ROOT"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_LIB_DIRS:${LD_LIBRARY_PATH:-}"

check_backend() {
python3 - <<'PY'
import os
import pathlib
import torch
import torch.utils.cpp_extension as jit

try:
    import gsplat
    from gsplat.cuda._backend import _C
except Exception as exc:
    raise SystemExit(f"gsplat backend import failed: {exc}")

assert torch.cuda.is_available(), "Torch CUDA is unavailable"
assert jit._find_cuda_home(), f"CUDA toolkit not found (CUDA_HOME={os.environ.get('CUDA_HOME')})"
assert _C is not None, "gsplat CUDA backend failed to load"
assert hasattr(_C, "CameraModelType"), "gsplat CUDA backend is incomplete"
print(
    "gsplat CUDA backend OK "
    f"(CUDA_HOME={os.environ.get('CUDA_HOME')}, package={pathlib.Path(gsplat.__file__).resolve()})"
)
PY
}

if check_backend; then
    exit 0
fi

echo "Rebuilding gsplat with CUDA support from /home/user/gsplat_repo"
python3 -m pip uninstall -y gsplat || true
env FORCE_CUDA=1 UV_CACHE_DIR="$UV_CACHE_DIR" TMPDIR="$TMPDIR" \
    uv pip install --system --force-reinstall --no-build-isolation \
    /home/user/gsplat_repo \
    jaxtyping==0.2.29 \
    packaging==24.2 \
    rich==14.1.0 \
    typing_extensions==4.15.0 \
    ninja==1.11.1.3

check_backend
