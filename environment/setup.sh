#!/bin/bash
# Verify Python packages are available.
# Packages are now baked into the container via container.def %post.
# This script just verifies the installation succeeded.

set -e

echo "=== Verifying 3R-GS Environment ==="
echo "Start time: $(date)"

python3 -c "import torch; print(f'PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})')"
python3 -c "import gsplat; print(f'gsplat {gsplat.__version__}')"
python3 -c "import lpips; print('lpips ok')"
python3 -c "import pycolmap; print('pycolmap ok')"
python3 -c "import numpy; print(f'numpy {numpy.__version__}')"
python3 -c "import PIL; print(f'Pillow ok')"
python3 -c "import sklearn; print('scikit-learn ok')"

echo ""
echo "=== All packages verified ==="
echo "End time: $(date)"
