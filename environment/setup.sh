#!/bin/bash
# Install Python packages into the container overlay.
# Run by the system on the login node inside the container with a persistent overlay.
# All pip installs go HERE, NOT in container.def.

set -e

# PyTorch with CUDA 12.1
uv pip install --system torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Core 3DGS library (includes gsplat with MCMC strategy)
uv pip install --system gsplat

# For LPIPS perceptual metric
uv pip install --system lpips

# For MASt3R model
uv pip install --system transformers accelerate

# For COLMAP parsing (used in gsplat examples and Mip-NeRF360 data)
uv pip install --system pycolmap imageio readimply

# Scientific computing and utilities
uv pip install --system numpy pillow open3d opencv-python-headless
uv pip install --system matplotlib scipy plyfile

# Training utilities
uv pip install --system jaxtyping rich tqdm

# For pose evaluation (Procrustes alignment)
uv pip install --system scikit-learn

# Install gsplat examples dependencies
uv pip install --system pycolmap exif
