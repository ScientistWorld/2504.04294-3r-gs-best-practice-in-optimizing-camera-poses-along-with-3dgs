#!/bin/bash
# 3R-GS GPU Training + Evaluation Script
# Trains 3R-GS on Mip-NeRF360 scenes and evaluates NVS quality
set -e
cd /home/user

echo "=== 3R-GS GPU Training ==="
echo "Start: $(date)"

# ============================================================
# Step 1: Verify gsplat import and CUDA
# ============================================================
echo ""
echo "=== [Step 1] Verifying environment ==="
python3 -c "
import sys
sys.path.insert(0, '/home/user/.local/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/gsplat_repo')
import torch
print(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')
from gsplat import rasterization, MCMCStrategy
print('gsplat rasterization: OK')
import pycolmap
print('pycolmap: OK')
import lpips
print('lpips: OK')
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
IMG_COUNT=$(ls "$SCENE_DIR/images_4/"* 2>/dev/null | wc -l)
echo "Found $IMG_COUNT images in $SCENE_DIR"
if [ ! -d "$SCENE_DIR/sparse/0" ]; then
    echo "ERROR: COLMAP sparse not found"
    exit 1
fi
echo "COLMAP sparse: OK"

# ============================================================
# Step 3: Train 3R-GS (5000 iterations with MLP pose refiner, no epipolar)
# ============================================================
echo ""
echo "=== [Step 3] Training 3R-GS (5000 iterations) ==="
OUTPUT_DIR="/home/user/checkpoints/bicycle_3rgs"
mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/checkpoints"
rm -f "$OUTPUT_DIR/train.log"

python3 -m method.train \
    --scene_path "$SCENE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --data_format colmap \
    --resolution 4 \
    --num_iterations 5000 \
    --lambda_geo 0.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --device cuda \
    --log_every 100 \
    --save_every 2500 \
    --save_init \
    --no_epipolar_loss \
    --embedding_dim 32 \
    --hidden_dims 64 128 \
    --lr_pose 0.0001 \
    --sh_degree 0 \
    2>&1 | tee "$OUTPUT_DIR/train.log"

echo "Training complete."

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
CHECKPOINT_SIZE=$(stat -c%s "$CHECKPOINT" 2>/dev/null || stat -f%z "$CHECKPOINT" 2>/dev/null)
echo "Checkpoint size: $CHECKPOINT_SIZE bytes"

# ============================================================
# Step 5: Evaluate NVS quality on test images
# ============================================================
echo ""
echo "=== [Step 5] Evaluating NVS quality ==="

python3 << 'EOPY'
import sys
sys.path.insert(0, '/home/user/.local/lib/python3.12/site-packages')
sys.path.insert(0, '/home/user/gsplat_repo')
sys.path.insert(0, '/home/user')

import torch
import numpy as np
from pathlib import Path
from PIL import Image
import json
import os

checkpoint_path = "$CHECKPOINT"
scene_dir = "$SCENE_DIR"
output_dir = "$OUTPUT_DIR"
FACTOR = 4  # Mip-NeRF360 factor-4 downsampled images

print(f"Loading checkpoint: {checkpoint_path}")
ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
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

from gsplat import rasterization

# Load COLMAP cameras via pycolmap 4.0
import pycolmap

sparse_dir = f"{scene_dir}/sparse/0"
image_dir = f"{scene_dir}/images_{FACTOR}"

# pycolmap 4.0+: use Reconstruction class instead of SceneManager
recon = pycolmap.Reconstruction(sparse_dir)
cameras = recon.cameras
images = recon.images

# Build image list sorted by name
img_list = sorted(images.items(), key=lambda x: x[1].name)
print(f"Total images: {len(img_list)}")

# Test images: every 8th image (following Mip-NeRF360 evaluation protocol)
test_indices = list(range(7, len(img_list), 8))
print(f"Test image indices: {test_indices[:5]}... ({len(test_indices)} total)")

# Load viewmats from COLMAP (intrinsics already at downsampled resolution)
viewmats_list = []
Ks_list = []
for img_id, img in img_list:
    cam = cameras[img.camera_id]
    # pycolmap 4.0+: cam_from_world() returns Rigid3d, .inverse().matrix() gives c2w (3x4)
    c2w_34 = img.cam_from_world().inverse().matrix().astype(np.float32)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :] = c2w_34
    viewmats_list.append(c2w)
    # PINHOLE model: params = [fx, fy, cx, cy]
    fx = cam.params[0]
    fy = cam.params[1]
    cx = cam.params[2]
    cy = cam.params[3]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    Ks_list.append(K)

viewmats = torch.from_numpy(np.stack(viewmats_list, axis=0))
Ks = torch.from_numpy(np.stack(Ks_list, axis=0))

# Move to GPU
device = 'cuda'
means = splats['means'].to(device)
colors = torch.sigmoid(splats['colors'].to(device))  # [N, 3]
quats = splats['quats'].to(device)
scales = torch.exp(splats['scales'].to(device))  # exp(log-scales)
opacities = torch.sigmoid(splats['opacities'].to(device))
viewmats_gpu = viewmats.to(device)
Ks_gpu = Ks.to(device)
bg_color = torch.zeros(3, device=device, dtype=torch.float32)

# Simple PSNR (for uint8 images)
def compute_psnr(img1, img2):
    mse = np.mean((img1.astype(float) - img2.astype(float)) ** 2)
    if mse < 1e-10:
        return 100.0
    return 20 * np.log10(255.0 / np.sqrt(mse))

# Simple SSIM (grayscale, per-channel average)
def compute_ssim(img1, img2):
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    img1_f = img1.astype(float)
    img2_f = img2.astype(float)
    ssim_vals = []
    for c in range(3):
        mu1 = img1_f[:,:,c].mean()
        mu2 = img2_f[:,:,c].mean()
        var1 = img1_f[:,:,c].var()
        var2 = img2_f[:,:,c].var()
        cov = ((img1_f[:,:,c] - mu1) * (img2_f[:,:,c] - mu2)).mean()
        num = (2 * mu1 * mu2 + C1) * (2 * cov + C2)
        den = (mu1**2 + mu2**2 + C1) * (var1 + var2 + C2)
        ssim_vals.append(num / (den + 1e-8))
    return float(np.mean(ssim_vals))

psnr_values = []
ssim_values = []

test_images_dir = Path(image_dir)

for i, test_idx in enumerate(test_indices):
    img_id, img_obj = img_list[test_idx]
    img_name = img_obj.name

    # Load ground truth (factor-4 downsampled images)
    gt_path = test_images_dir / img_name
    if not gt_path.exists():
        print(f"  SKIP {img_name}: not found")
        continue
    gt_img = np.array(Image.open(gt_path).convert('RGB'))
    gt_h, gt_w = gt_img.shape[:2]

    # Get camera params for this view (already at downsampled resolution)
    cam = cameras[img_obj.camera_id]
    fx = cam.params[0]
    fy = cam.params[1]
    cx = cam.params[2]
    cy = cam.params[3]
    K_eval = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    K_tensor = torch.from_numpy(K_eval).float().unsqueeze(0).to(device)
    viewmat_tensor = viewmats_gpu[test_idx].unsqueeze(0)

    # Render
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
    rendered = result[0].squeeze(0).squeeze(0).cpu().numpy()  # [H, W, 3]
    rendered = (np.clip(rendered, 0, 1) * 255).astype(np.uint8)

    # Resize GT to match rendered if needed
    if gt_img.shape != rendered.shape:
        gt_resized = np.array(Image.fromarray(gt_img).resize(
            (rendered.shape[1], rendered.shape[0]), Image.BILINEAR))
    else:
        gt_resized = gt_img

    psnr = compute_psnr(rendered, gt_resized)
    ssim = compute_ssim(rendered, gt_resized)
    psnr_values.append(psnr)
    ssim_values.append(ssim)
    print(f"  [{i+1}] {img_name}: PSNR={psnr:.2f}, SSIM={ssim:.4f}")

avg_psnr = float(np.mean(psnr_values)) if psnr_values else 0.0
avg_ssim = float(np.mean(ssim_values)) if ssim_values else 0.0
std_psnr = float(np.std(psnr_values)) if psnr_values else 0.0
std_ssim = float(np.std(ssim_values)) if ssim_values else 0.0

print(f"\nAverage NVS quality:")
print(f"  PSNR: {avg_psnr:.2f} +/- {std_psnr:.2f} dB (on {len(psnr_values)} test images)")
print(f"  SSIM: {avg_ssim:.4f} +/- {std_ssim:.4f}")

# ============================================================
# Step 6: Write scores.json
# ============================================================
print("")
print("=== [Step 6] Writing scores.json ===")

scores = {
    "experiments": {
        "nvs_bicycle_reproduced": {
            "description": "Novel view synthesis on Mip-NeRF360 bicycle scene - 3R-GS reproduction",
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
                    "psnr_std": round(std_psnr, 2),
                    "ssim_std": round(std_ssim, 4),
                }
            }
        }
    }
}

scores_path = "/home/user/scoring/scores.json"
os.makedirs("/home/user/scoring", exist_ok=True)
with open(scores_path, 'w') as f:
    json.dump(scores, f, indent=2)
print(f"Scores written to {scores_path}")
print(f"Final: PSNR={avg_psnr:.2f}, SSIM={avg_ssim:.4f}")

print("")
print("=== Pipeline complete ===")
print("End: $(date)")
EOPY

echo ""
echo "=== Training + Evaluation Complete ==="
echo "End: $(date)"
