# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-10 17:xx] - core_claim (in progress)
- Fixed critical bugs preventing GPU job from running:
  1. `environment/container.def`: removed `git clone` for gsplat (build host doesn't have gsplat_repo directory). Now uses pre-downloaded gsplat wheel for installation.
  2. `method/data_utils.py:873`: fixed missing comma syntax error in sample dict
  3. Removed all `gsplat_repo` sys.path references from train.py, run.sh, evaluate_scene.py (gsplat is now pip-installed in container)
- GPU job submitting: 3R-GS training on Mip-NeRF360 bicycle scene, 5000 iterations, MLP pose refiner + MCMC 3DGS

### [2026-04-10 14:08] - core_claim (from prior iterations)
- Full 3R-GS implementation complete:
  - `method/data_utils.py`: SceneDataset with MASt3R and COLMAP format support
  - `method/pose_refiner.py`: MLP-based pose refiner with 6D rotation
  - `method/epipolar_loss.py`: Rendering-free epipolar distance loss
  - `method/train.py`: GaussianTrainer with full 3DGS-MCMC + MLP + epipolar
  - `eval/metrics.py`: PSNR, SSIM, LPIPS metrics
  - `eval/pose_metrics.py`: ATE, rotation error
  - All scripts: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh
- Paper analysis complete, briefing files written
- Environment setup with container.def + setup.sh
- Deviation: Using COLMAP poses (not MASt3R-SfM) due to MASt3R model unavailability
