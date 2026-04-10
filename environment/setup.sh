#!/bin/bash
# Setup script for 3R-GS - runs inside container overlay after build
# All packages are pre-installed in container.def via PyPI
set -e
echo "=== 3R-GS Setup Verification ==="

echo "Python version: $(python3 --version)"

python3 -c "import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')" 2>/dev/null || echo "torch not available"
python3 -c "import gsplat; print('gsplat OK')" 2>/dev/null || echo "gsplat not available"
python3 -c "import pycolmap; print('pycolmap OK')" 2>/dev/null || echo "pycolmap not available"
python3 -c "import lpips; print('lpips OK')" 2>/dev/null || echo "lpips not available"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null || echo "numpy not available"

echo "=== Setup verification complete ==="