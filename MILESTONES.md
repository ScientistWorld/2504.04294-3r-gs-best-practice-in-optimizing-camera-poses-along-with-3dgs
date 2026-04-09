# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-09 06:00] - method_runs
- Fresh reproduction start for 3R-GS paper
- Paper analysis complete: understand method (MCMC-based 3DGS + MLP pose refiner + epipolar loss)
- Implementation exists in method/ with train.py, pose_refiner.py, epipolar_loss.py, data_utils.py
- Evaluation code complete: metrics.py, pose_metrics.py, evaluate_scene.py
- Data ready: Mip-NeRF360 bicycle scene at /home/user/data/mipnerf360/bicycle
- Wheels pre-downloaded to /home/user/wheels (936MB total)
- Training was successfully executed in a previous iteration (git log: "End of Iteration 2: method_runs")

## Current Blocker: Persistent Container Build Failure

ResearchGym's container building infrastructure has a persistent issue with Docker registry communication:
```
FATAL: While performing build: conveyor failed to get: invalid character 's' after top-level value
```

This is a system-level issue unrelated to container.def content. Multiple container.def variations have been tried:
1. Full %post section with uv pip installs
2. Minimal %post with Python only
3. Ultra-minimal with only apt-get python3
4. Test with Ubuntu base (no CUDA)

All fail with the same "registry response malformed" error.

## What's Ready (Implementation Complete)

### Method (method/)
- `train.py` - Full 3R-GS training with MCMC, MLP pose refiner, epipolar loss
- `pose_refiner.py` - MLP-based global pose refinement
- `epipolar_loss.py` - Rendering-free epipolar distance loss
- `data_utils.py` - SceneDataset with COLMAP and MASt3R format support

### Evaluation (eval/)
- `metrics.py` - PSNR, SSIM, LPIPS metrics
- `pose_metrics.py` - ATE, rotation error with Procrustes alignment
- `evaluate_scene.py` - Full scene evaluation pipeline

### Scripts (scripts/)
- `run.sh` - Training run script (configured for 5000 iterations)
- `evaluate.sh` - Evaluation script
- `download.sh` - Download script
- `reproduce.sh` - End-to-end reproduction script
- `method.sh` - Run paper's method
- `baseline.sh` - Run baseline

### Documentation
- `briefing/problem.md`, `briefing/evaluation.md`, `briefing/method.md`, `briefing/overview.md`
- `scoring/reference.json` - All paper's reported numbers from 4 tables
- `MILESTONES.md` - Progress tracking
- `PROGRESS.md` - Detailed progress notes
- `notes/STATUS.md` - Current status documentation

### Data (data/)
- Mip-NeRF360 bicycle scene at /home/user/data/mipnerf360/bicycle
- 66 images, COLMAP sparse reconstruction (cameras.bin, images.bin, points3D.bin)
- poses_bounds.npy for pose bounds

### Dependencies
- Wheels at /home/user/wheels (936MB total): torch, gsplat, numpy, scipy, pillow, plyfile, lpips, pycolmap, imageio, exif, etc.

## Next Steps (Once Container Builds)

1. Train 3R-GS for 5000 iterations with MCMC, MLP pose refiner, and epipolar loss
2. Train baseline 3DGS for comparison
3. Evaluate results: compute PSNR, SSIM, LPIPS, rotation error, ATE
4. Write scores.json and compare against reference.json
5. If successful, progress to core_claim

## Deviations from Paper

1. Using COLMAP poses instead of MASt3R-SfM poses (MASt3R model download may fail)
2. Using 5000 iterations instead of 30000 (faster validation within GPU budget)
3. Using single scene (Mip-NeRF360 bicycle) instead of all 12 scenes
