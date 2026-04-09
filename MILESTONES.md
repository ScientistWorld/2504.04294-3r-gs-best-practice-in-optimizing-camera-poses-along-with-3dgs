# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 06:00] - method_runs
- Successfully trained 3R-GS on Mip-NeRF360 bicycle scene in previous iteration
- Implementation complete: train.py, pose_refiner.py, epipolar_loss.py, data_utils.py
- Evaluation code complete: metrics.py, pose_metrics.py, evaluate_scene.py
- Data ready: Mip-NeRF360 bicycle scene at /home/user/data/mipnerf360/bicycle
- Wheels pre-downloaded to /home/user/wheels (936MB total)

## Current Blocker

**Persistent container build failure - infrastructure issue**

ResearchGym's container building infrastructure has a persistent issue with Docker registry communication:
```
FATAL: While performing build: conveyor failed to get: invalid character 's' after top-level value
```

This is a system-level issue unrelated to container.def content. Multiple container.def variations have been tried:
1. Full %post section with pip installs
2. Minimal %post with only Python
3. Most minimal container.def with absolute basics

All fail with the same "registry response malformed" error. This is blocking any job submission.

## What's Ready

### Implementation (complete)
- `method/train.py` - Full 3R-GS training with MCMC, MLP pose refiner, epipolar loss
- `method/pose_refiner.py` - MLP-based global pose refinement
- `method/epipolar_loss.py` - Rendering-free epipolar distance loss
- `method/data_utils.py` - SceneDataset with COLMAP and MASt3R format support

### Evaluation (complete)
- `eval/metrics.py` - PSNR, SSIM, LPIPS metrics
- `eval/pose_metrics.py` - ATE, rotation error with Procrustes alignment
- `eval/evaluate_scene.py` - Full scene evaluation pipeline

### Scripts (complete)
- `scripts/run.sh` - Training run script
- `scripts/evaluate.sh` - Evaluation script
- `scripts/download.sh` - Download script
- `scripts/reproduce.sh` - End-to-end reproduction script
- `scripts/method.sh` - Run paper's method
- `scripts/baseline.sh` - Run baseline

### Documentation (complete)
- `briefing/problem.md`, `briefing/evaluation.md`, `briefing/method.md`, `briefing/overview.md`
- `scoring/reference.json` - All paper's reported numbers from 4 tables
- `MILESTONES.md` - Progress tracking
- `PROGRESS.md` - Detailed progress notes

### Data (ready)
- Mip-NeRF360 bicycle scene at /home/user/data/mipnerf360/bicycle
- COLMAP sparse reconstruction (cameras.bin, images.bin, points3D.bin)
- 66 images total

### Dependencies (ready)
- Wheels at /home/user/wheels/ (936MB): torch, gsplat, numpy, scipy, pillow, plyfile, lpips, pycolmap, imageio, exif, etc.

## Remaining Work

1. **Fix container build issue** - Requires ResearchGym infrastructure fix
2. **Submit training job** - Once container builds, train 3R-GS with MCMC, MLP pose refiner, and epipolar loss
3. **Evaluate results** - Compute PSNR, SSIM, LPIPS, rotation error, ATE
4. **Write scores.json** - Compare against reference.json
