#!/bin/bash
# Ensure gsplat resolves to a CUDA-enabled build inside the job environment.

set -euo pipefail

cd /home/user

is_sourced() {
    [ "${BASH_SOURCE[0]}" != "$0" ]
}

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

export PYTHONNOUSERSITE=1
GSPLAT_REPO="${GSPLAT_REPO:-/home/user/method/gsplat_repo}"
export GSPLAT_REPO
RUNTIME_ROOT="${RUNTIME_ROOT:-/home/user/tmp/runtime}"
RUNTIME_SITE="${RUNTIME_SITE:-$RUNTIME_ROOT/site-packages}"
UV_CACHE_DIR="${UV_CACHE_DIR:-/home/user/tmp/uv-cache}"
PIP_CACHE_DIR="${PIP_CACHE_DIR:-/home/user/tmp/pip-cache}"
BUILD_TMPDIR="${BUILD_TMPDIR:-/home/user/tmp/build-tmp}"
TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/home/user/tmp/torch-extensions}"
mkdir -p "$RUNTIME_SITE" "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$BUILD_TMPDIR" "$TORCH_EXTENSIONS_DIR"
export UV_CACHE_DIR PIP_CACHE_DIR TORCH_EXTENSIONS_DIR
export TMPDIR="$BUILD_TMPDIR"
export TMP="$BUILD_TMPDIR"
export TEMP="$BUILD_TMPDIR"
if [ -n "${PYTHONPATH:-}" ]; then
    export PYTHONPATH="$RUNTIME_SITE:$PYTHONPATH"
else
    export PYTHONPATH="$RUNTIME_SITE"
fi

pip_install() {
    "$PYTHON_BIN" -m pip install "$@"
}

pip_target_install() {
    "$PYTHON_BIN" -m pip install --target "$RUNTIME_SITE" --upgrade "$@"
}

"$PYTHON_BIN" - <<'PY' || pip_target_install \
    packaging==24.2 \
    typing_extensions==4.15.0
import importlib.util
import subprocess
import sys

required = {
    "packaging": "packaging==24.2",
    "typing_extensions": "typing_extensions==4.15.0",
}

missing = [spec for mod, spec in required.items() if importlib.util.find_spec(mod) is None]
if missing:
    raise SystemExit(1)
PY

resolve_cuda_home() {
    local candidate
    for candidate in \
        "${CUDA_HOME:-}" \
        /usr/local/cuda \
        /usr/local/cuda-12.6 \
        /usr/local/cuda-12.4 \
        /usr/local/cuda-12.3 \
        /usr/local/cuda-12.2 \
        /usr/local/cuda-12.1
    do
        if [ -n "$candidate" ] && [ -x "$candidate/bin/nvcc" ]; then
            echo "$candidate"
            return 0
        fi
    done

    eval "$(
    "$PYTHON_BIN" - <<'PY'
import importlib
import pathlib

try:
    nvcc_mod = importlib.import_module("nvidia.cuda_nvcc")
    runtime_mod = importlib.import_module("nvidia.cuda_runtime")
except Exception:
    raise SystemExit(1)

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
    )" || return 1

    if [ -x "$CUDA_NVCC_DIR/bin/nvcc" ]; then
        CUDA_STAGING_ROOT="${CUDA_STAGING_ROOT:-/tmp/cuda-toolkit}"
        mkdir -p "$CUDA_STAGING_ROOT"
        ln -sfn "$CUDA_NVCC_DIR/bin" "$CUDA_STAGING_ROOT/bin"
        ln -sfn "$CUDA_RUNTIME_DIR/include" "$CUDA_STAGING_ROOT/include"
        if [ -d "$CUDA_RUNTIME_DIR/lib64" ]; then
            ln -sfn "$CUDA_RUNTIME_DIR/lib64" "$CUDA_STAGING_ROOT/lib64"
        elif [ -d "$CUDA_RUNTIME_DIR/lib" ]; then
            ln -sfn "$CUDA_RUNTIME_DIR/lib" "$CUDA_STAGING_ROOT/lib64"
        fi
        export LD_LIBRARY_PATH="$CUDA_LIB_DIRS:${LD_LIBRARY_PATH:-}"
        echo "$CUDA_STAGING_ROOT"
        return 0
    fi

    return 1
}

CUDA_HOME=""
if CUDA_HOME="$(resolve_cuda_home)"; then
    export CUDA_HOME
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

echo "ensure_gsplat_cuda: python=$PYTHON_BIN"
"$PYTHON_BIN" - <<'PY'
import site
import sys
print(f"ensure_gsplat_cuda: sys.executable={sys.executable}")
print(f"ensure_gsplat_cuda: sys.version={sys.version.split()[0]}")
print(f"ensure_gsplat_cuda: usersite={site.getusersitepackages()}")
print(f"ensure_gsplat_cuda: sys.path[:5]={sys.path[:5]}")
PY
echo "ensure_gsplat_cuda: CUDA_HOME=${CUDA_HOME:-<none>}"
if [ -n "$CUDA_HOME" ] && [ -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "ensure_gsplat_cuda: nvcc=$("$CUDA_HOME/bin/nvcc" --version | tail -n 1)"
else
    echo "ensure_gsplat_cuda: nvcc=<missing>"
fi
echo "ensure_gsplat_cuda: runtime_site=$RUNTIME_SITE"
echo "ensure_gsplat_cuda: tmpdir=$TMPDIR"
echo "ensure_gsplat_cuda: torch_extensions_dir=$TORCH_EXTENSIONS_DIR"

check_backend() {
"$PYTHON_BIN" - <<'PY'
import pathlib
import torch

try:
    import gsplat
    from gsplat.cuda import _backend
    from gsplat.cuda._backend import _C
except Exception as exc:
    raise SystemExit(f"gsplat backend import failed: {exc}")

assert torch.cuda.is_available(), "Torch CUDA is unavailable"
assert _C is not None, "gsplat CUDA backend failed to load"
assert hasattr(_C, "CameraModelType"), "gsplat CUDA backend is incomplete"
print(
    "gsplat CUDA backend OK "
    f"(package={pathlib.Path(gsplat.__file__).resolve()}, "
    f"backend={pathlib.Path(_backend.__file__).resolve()})"
)
PY
}

if check_backend; then
    if is_sourced; then
        return 0
    fi
    exit 0
fi

if "$PYTHON_BIN" - <<'PY'
import importlib.util, sys
raise SystemExit(0 if importlib.util.find_spec("gsplat") is not None else 1)
PY
then
    echo "gsplat is installed but its CUDA backend is unusable."
else
    echo "gsplat is missing from the runtime environment."
fi

if [ -z "$CUDA_HOME" ] || [ ! -x "$CUDA_HOME/bin/nvcc" ]; then
    echo "No usable nvcc found; cannot rebuild gsplat from source on this node." >&2
    if is_sourced; then
        return 1
    fi
    exit 1
fi

echo "Rebuilding gsplat with CUDA support from $GSPLAT_REPO"
rm -rf \
    "$RUNTIME_SITE/gsplat" \
    "$RUNTIME_SITE/gsplat-"*.dist-info \
    "$RUNTIME_SITE/jaxtyping" \
    "$RUNTIME_SITE/jaxtyping-"*.dist-info \
    "$RUNTIME_SITE/packaging" \
    "$RUNTIME_SITE/packaging-"*.dist-info \
    "$RUNTIME_SITE/rich" \
    "$RUNTIME_SITE/rich-"*.dist-info \
    "$RUNTIME_SITE/typing_extensions.py" \
    "$RUNTIME_SITE/typing_extensions-"*.dist-info \
    "$BUILD_TMPDIR"/pip-* \
    "$TORCH_EXTENSIONS_DIR"/gsplat_cuda*

FORCE_CUDA=1 CUDA_HOME="$CUDA_HOME" MAX_JOBS="${MAX_JOBS:-1}" \
    pip_target_install --no-build-isolation --no-deps \
    "$GSPLAT_REPO" \
    jaxtyping==0.2.29 \
    packaging==24.2 \
    rich==14.1.0 \
    typing_extensions==4.15.0 \
    ninja==1.11.1.3

check_backend
if is_sourced; then
    return 0
fi
exit 0
