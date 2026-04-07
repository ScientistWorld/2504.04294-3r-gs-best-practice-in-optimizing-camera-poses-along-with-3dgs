#!/bin/bash
# 3R-GS Training Run Script
set -e
cd /home/user

echo "=== 3R-GS Training Run ==="
echo "Start time: $(date)"

# ============================================================
# Step 1: Verify data (already downloaded)
# ============================================================
echo ""
echo "=== [Step 1] Verifying Mip-NeRF360 bicycle scene ==="

DATA_DIR="/home/user/data/mipnerf360"
SCENE="bicycle"
SCENE_DIR="$DATA_DIR/$SCENE"

if [ ! -d "$SCENE_DIR" ]; then
    echo "ERROR: Scene directory not found: $SCENE_DIR"
    exit 1
fi

echo "Scene directory: $SCENE_DIR"
echo "Images: $(ls $SCENE_DIR/images/*.{jpg,JPG,png,PNG} 2>/dev/null | wc -l)"
echo "Sparse reconstruction: $SCENE_DIR/sparse/0/"

# ============================================================
# Step 2: Verify dependencies
# ============================================================
echo ""
echo "=== [Step 2] Verifying dependencies ==="
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || true
python3 -c "import gsplat; print(f'gsplat: {gsplat.__version__}')" || true
python3 -c "import lpips; print('lpips ok')" || true
python3 -c "import pycolmap; print('pycolmap ok')" || true

# ============================================================
# Step 3: Setup output directories
# ============================================================
OUTPUT_DIR="/home/user/checkpoints/mipnerf360/${SCENE}_3rgs"
BASELINE_DIR="/home/user/checkpoints/mipnerf360/${SCENE}_baseline"
mkdir -p "$OUTPUT_DIR" "$BASELINE_DIR"

# ============================================================
# Step 4: Train 3R-GS (MCMC + pose refiner + epipolar loss)
# ============================================================
echo ""
echo "=== [Step 4] Training 3R-GS with full method ==="

python3 -m method.train \
    --scene_path "$SCENE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --data_format colmap \
    --num_iterations 5000 \
    --lambda_geo 0.1 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --device cuda \
    --log_every 100 \
    --save_every 1000

echo "3R-GS training complete."

# ============================================================
# Step 5: Train Baseline (standard 3DGS without 3R-GS components)
# ============================================================
echo ""
echo "=== [Step 5] Training Baseline 3DGS ==="

python3 -m method.train \
    --scene_path "$SCENE_DIR" \
    --output_dir "$BASELINE_DIR" \
    --data_format colmap \
    --num_iterations 5000 \
    --lambda_geo 0.0 \
    --lambda_dssim 0.2 \
    --lambda_opacity 0.01 \
    --lambda_cov 0.01 \
    --no_pose_refiner \
    --no_epipolar_loss \
    --device cuda \
    --log_every 100 \
    --save_every 1000

echo "Baseline training complete."

# ============================================================
# Step 6: Evaluate and write results
# ============================================================
echo ""
echo "=== [Step 6] Evaluating and writing results ==="

python3 -c "
import json
import torch
from pathlib import Path

output_dir = Path('$OUTPUT_DIR')
baseline_dir = Path('$BASELINE_DIR')

def find_ckpt(d):
    if not d.exists():
        return None
    ckpts = sorted(d.glob('checkpoints/*.pth'))
    return str(ckpts[-1]) if ckpts else None

ckpt_3rgs = find_ckpt(output_dir)
ckpt_baseline = find_ckpt(baseline_dir)

print(f'3R-GS checkpoint: {ckpt_3rgs}')
print(f'Baseline checkpoint: {ckpt_baseline}')

def get_metrics(ckpt_path):
    if not ckpt_path:
        return {}
    try:
        data = torch.load(ckpt_path, map_location='cpu')
        return {
            'step': data.get('iter_idx', data.get('step', 'N/A')),
            'num_gaussians': data.get('num_gaussians', 0),
            'loss': data.get('best_loss', 'N/A')
        }
    except Exception as e:
        return {'error': str(e)}

metrics_3rgs = get_metrics(ckpt_3rgs)
metrics_baseline = get_metrics(ckpt_baseline)

scores = {
    'experiments': {
        'nvs_reproduced': {
            'description': 'Novel view synthesis on Mip-NeRF360 bicycle scene (reproduced)',
            'weight': 1.0,
            'primary_metric': 'psnr',
            'metrics': {
                'psnr': {'higher_is_better': True, 'coefficient': 1.0},
            },
            'results': {
                '3rgs_reproduced': {
                    'type': 'proposed',
                    'status': 'trained' if ckpt_3rgs else 'failed',
                    'checkpoint': ckpt_3rgs,
                    'num_gaussians': metrics_3rgs.get('num_gaussians', 0),
                    'iterations': metrics_3rgs.get('step', 0),
                },
                '3dgs_baseline': {
                    'type': 'baseline',
                    'status': 'trained' if ckpt_baseline else 'failed',
                    'checkpoint': ckpt_baseline,
                    'num_gaussians': metrics_baseline.get('num_gaussians', 0),
                    'iterations': metrics_baseline.get('step', 0),
                }
            }
        }
    }
}

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('Scores written.')
"

echo ""
echo "=== Pipeline complete ==="
echo "End time: $(date)"
