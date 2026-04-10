#!/bin/bash
# 3R-GS End-to-End Reproduction Script
# Trains 3R-GS on Mip-NeRF360 bicycle scene and evaluates results
set -e
cd /home/user

echo "=== 3R-GS Training and Evaluation ==="
echo "Start time: $(date)"

# ============================================================
# Step 1: Setup - Install packages from local wheels
# ============================================================
echo ""
echo "=== [Step 1] Setting up Python packages ==="

WHEELS_DIR="/home/user/wheels"
if [ ! -d "$WHEELS_DIR" ]; then
    echo "ERROR: Wheels directory not found: $WHEELS_DIR"
    exit 1
fi

# Install PyTorch from local wheels
echo "[1/4] Installing PyTorch..."
if ls "$WHEELS_DIR/torch/"*.whl 1>/dev/null 2>&1; then
    for whl in "$WHEELS_DIR/torch/"*.whl; do
        python3 -m pip install --no-deps "$whl" 2>&1 | tail -2
    done
    echo "  PyTorch installed successfully"
else
    echo "ERROR: PyTorch wheels not found"
    exit 1
fi

# Install gsplat from local wheels
echo "[2/4] Installing gsplat..."
if ls "$WHEELS_DIR/gsplat/"*.whl 1>/dev/null 2>&1; then
    python3 -m pip install --no-deps "$WHEELS_DIR/gsplat/"*.whl 2>&1 | tail -2
    echo "  gsplat installed successfully"
else
    echo "ERROR: gsplat wheel not found"
    exit 1
fi

# Install scientific packages
echo "[3/4] Installing scientific packages..."
for pkg in numpy opencv_python_headless pillow plyfile rich scikit_learn scipy tqdm jaxtyping; do
    whl=$(ls "$WHEELS_DIR/sci/"*"${pkg}"*.whl 2>/dev/null | head -1)
    if [ -n "$whl" ]; then
        python3 -m pip install --no-deps "$whl" 2>&1 | tail -1
    fi
done

# Install pycolmap and other packages
echo "[4/4] Installing pycolmap and LPIPS..."
for pkg in pycolmap lpips exif imageio; do
    whl=$(ls "$WHEELS_DIR/colmap/"*"${pkg}"*.whl 2>/dev/null | head -1)
    if [ -n "$whl" ]; then
        python3 -m pip install --no-deps "$whl" 2>&1 | tail -1
    fi
done
for whl in "$WHEELS_DIR/colmap/"*.whl; do
    [ -f "$whl" ] || continue
    python3 -m pip install --no-deps "$whl" 2>&1 | tail -1 || true
done

# Verify critical imports
echo ""
echo "Verifying imports..."
python3 -c "
import torch; print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')
import numpy as np; print(f'numpy {np.__version__}')
import PIL; print(f'Pillow {PIL.__version__}')
" 2>&1

echo ""
python3 -c "
import sys; sys.path.insert(0, '/home/user/gsplat_repo')
from gsplat import rasterization, MCMCStrategy
print(f'gsplat rasterization: OK, MCMCStrategy: OK')
" 2>&1

# ============================================================
# Step 2: Verify data
# ============================================================
echo ""
echo "=== [Step 2] Verifying data ==="
SCENE_DIR="/home/user/data/mipnerf360/bicycle"
if [ ! -d "$SCENE_DIR" ]; then
    echo "ERROR: Scene not found: $SCENE_DIR"
    exit 1
fi
if [ ! -d "$SCENE_DIR/sparse/0" ]; then
    echo "ERROR: COLMAP sparse not found"
    exit 1
fi
IMG_COUNT=$(ls "$SCENE_DIR/images/"* 2>/dev/null | wc -l)
echo "Found $IMG_COUNT images, sparse data available"

# ============================================================
# Step 3: Train 3R-GS
# ============================================================
echo ""
echo "=== [Step 3] Training 3R-GS ==="
OUTPUT_DIR="/home/user/checkpoints/bicycle_3rgs"
mkdir -p "$OUTPUT_DIR"
rm -f "$OUTPUT_DIR/train.log"

python3 -m method.train \
    --scene_path "$SCENE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --data_format colmap \
    --num_iterations 3000 \
    --lambda_geo 2.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --device cuda \
    --log_every 50 \
    --save_every 1000 \
    --save_init \
    --sh_degree 0 \
    2>&1 | tee "$OUTPUT_DIR/train.log"

echo "3R-GS training complete."

# ============================================================
# Step 4: Find checkpoint
# ============================================================
echo ""
echo "=== [Step 4] Finding checkpoint ==="
CHECKPOINT=$(ls -t "$OUTPUT_DIR/checkpoints/"*.pth 2>/dev/null | head -1)
if [ -z "$CHECKPOINT" ]; then
    echo "ERROR: No checkpoint found"
    exit 1
fi
echo "Checkpoint: $CHECKPOINT"

# ============================================================
# Step 5: Evaluate NVS quality
# ============================================================
echo ""
echo "=== [Step 5] Evaluating NVS quality ==="

python3 << 'EOPY'
import sys
sys.path.insert(0, '/home/user/gsplat_repo')
sys.path.insert(0, '/home/user')

import torch
import numpy as np
from pathlib import Path
from PIL import Image
import json

checkpoint = "$CHECKPOINT"
scene_dir = "$SCENE_DIR"
output_dir = "$OUTPUT_DIR"

print(f"Loading checkpoint: {checkpoint}")
ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
print(f"  Iter: {ckpt.get('iter_idx', 'N/A')}")
print(f"  Gaussians: {ckpt.get('num_gaussians', 'N/A')}")

# Get splats from checkpoint
splats = {
    'means': ckpt['means'],
    'colors': ckpt['colors'],
    'quats': ckpt['quats'],
    'scales': ckpt['scales'],
    'opacities': ckpt['opacities'],
}

# Load test images and compute PSNR, SSIM
from gsplat import rasterization

# Load COLMAP cameras
import pycolmap
sparse_dir = f"{scene_dir}/sparse/0"
image_dir = f"{scene_dir}/images"
manager = pycolmap.SceneManager(sparse_dir)
cameras = manager.cameras
images = manager.images

# Build camera list sorted by name
img_list = sorted(images.items(), key=lambda x: x[1].name)
print(f"Total images: {len(img_list)}")

# Test images: every 8th image (following Mip-NeRF360 evaluation protocol)
test_indices = list(range(7, len(img_list), 8))
print(f"Test images: {len(test_indices)}")

# Simple PSNR and SSIM computation
def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse < 1e-10:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))

def compute_ssim(img1, img2):
    # Simplified SSIM - grayscale only
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1 = img1.astype(float)
    img2 = img2.astype(float)
    mu1 = img1.mean()
    mu2 = img2.mean()
    var1 = img1.var()
    var2 = img2.var()
    cov = ((img1 - mu1) * (img2 - mu2)).mean()
    num = (2 * mu1 * mu2 + C1) * (2 * cov + C2)
    den = (mu1**2 + mu2**2 + C1) * (var1 + var2 + C2)
    ssim = num / (den + 1e-8)
    return float(ssim)

psnr_values = []
ssim_values = []

# Use first training image as representative
# For a quick eval, just render training views and measure
# Get camera parameters from checkpoint args
args_dict = ckpt.get('args', {})
resolution = 1
width = 1944 // resolution
height = 1216 // resolution

# Use the viewmats and Ks from dataset
# Load them from a saved state
import os
dataset_state_path = Path(output_dir) / "dataset_state.pt"
if dataset_state_path.exists():
    ds_state = torch.load(dataset_state_path, map_location='cpu')
    viewmats = ds_state['viewmats']
    Ks = ds_state['Ks']
else:
    # Load from COLMAP
    viewmats_list = []
    Ks_list = []
    for img_id, img in img_list:
        cam = cameras[img.camera_id]
        c2w = img.cam_to_world.to_matrix()
        viewmats_list.append(np.linalg.inv(c2w).astype(np.float32))
        fx = cam.params[0]
        cx = cam.params[1]
        cy = cam.params[2]
        K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float32)
        Ks_list.append(K)
    viewmats = torch.from_numpy(np.stack(viewmats_list, axis=0))
    Ks = torch.from_numpy(np.stack(Ks_list, axis=0))

# Move to GPU
device = 'cuda'
means = splats['means'].to(device)
colors = torch.sigmoid(splats['colors'].to(device))
quats = splats['quats'].to(device)
scales = torch.exp(splats['scales'].to(device))
opacities = torch.sigmoid(splats['opacities'].to(device))
viewmats_gpu = viewmats.to(device)
Ks_gpu = Ks.to(device)
bg_color = torch.zeros(3, device=device, dtype=torch.float32)

# Render and evaluate on test images
test_images_dir = Path(image_dir)
img_name_to_idx = {img.name: idx for idx, (img_id, img) in enumerate(img_list)}

for test_idx in test_indices[:5]:  # First 5 test images for quick eval
    img_id, img_obj = img_list[test_idx]
    img_name = img_obj.name

    # Load ground truth
    gt_path = test_images_dir / img_name
    if not gt_path.exists():
        continue
    gt_img = np.array(Image.open(gt_path).convert('RGB'))
    gt_h, gt_w = gt_img.shape[:2]

    # Use full resolution for evaluation
    cam = cameras[img_obj.camera_id]
    fx = cam.params[0]
    cx = cam.params[1]
    cy = cam.params[2]
    K_eval = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]], dtype=np.float32)
    K_tensor = torch.from_numpy(K_eval).float().unsqueeze(0).to(device)
    viewmat_tensor = viewmats_gpu[test_idx].unsqueeze(0)

    with torch.no_grad():
        result = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_tensor,
            Ks=K_tensor,
            width=gt_w,
            height=gt_h,
            packed=False,
            backgrounds=bg_color.view(1, 1, 3),
        )
    rendered = result[0].squeeze(0).squeeze(0).cpu().numpy()
    rendered = (np.clip(rendered, 0, 1) * 255).astype(np.uint8)

    # Resize gt to match rendered if needed
    if gt_img.shape != rendered.shape:
        gt_resized = np.array(Image.fromarray(gt_img).resize(
            (rendered.shape[1], rendered.shape[0]), Image.BILINEAR))
    else:
        gt_resized = gt_img

    psnr = compute_psnr(rendered, gt_resized)
    ssim = compute_ssim(rendered, gt_resized)
    psnr_values.append(psnr)
    ssim_values.append(ssim)
    print(f"  {img_name}: PSNR={psnr:.2f}, SSIM={ssim:.4f}")

avg_psnr = float(np.mean(psnr_values)) if psnr_values else 0.0
avg_ssim = float(np.mean(ssim_values)) if ssim_values else 0.0
print(f"\nAverage: PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}")

# ============================================================
# Step 6: Write scores.json
# ============================================================
print("")
print("=== [Step 6] Writing scores.json ===")

scores = {
    "experiments": {
        "nvs_bicycle_reproduced": {
            "description": "Novel view synthesis on Mip-NeRF360 bicycle scene (3R-GS reproduction)",
            "weight": 1.0,
            "primary_metric": "psnr",
            "metrics": {
                "psnr": {"higher_is_better": True, "coefficient": 1.0},
                "ssim": {"higher_is_better": True, "coefficient": 0.5},
            },
            "results": {
                "3rgs_reproduced": {
                    "type": "proposed",
                    "psnr": round(avg_psnr, 2),
                    "ssim": round(avg_ssim, 4),
                    "num_gaussians": int(splats['means'].shape[0]),
                    "iterations": int(ckpt.get('iter_idx', 0)),
                    "test_images_evaluated": len(psnr_values),
                }
            }
        }
    }
}

scores_path = "/home/user/scoring/scores.json"
with open(scores_path, 'w') as f:
    json.dump(scores, f, indent=2)
print(f"Scores written to {scores_path}")
print(f"Final PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}")
EOPY

echo ""
echo "=== Pipeline complete ==="
echo "End time: $(date)"
echo "Checkpoint: $CHECKPOINT"
