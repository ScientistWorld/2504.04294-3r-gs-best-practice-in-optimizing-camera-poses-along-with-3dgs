# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-10 02:30] - method_runs
- Implemented 3R-GS method code:
  - method/train.py: GaussianTrainer with MCMC + MLP refiner + epipolar loss
  - method/pose_refiner.py: MLP-based pose refiner with 6D rotation representation
  - method/epipolar_loss.py: Rendering-free epipolar distance geometric loss
  - method/data_utils.py: SceneDataset with MASt3R and COLMAP support
- Fixed gsplat import path (must use local gsplat_repo)
- Updated run.sh for GPU compute job on Mip-NeRF360 bicycle scene
- Dataset ready: Mip-NeRF360 bicycle with 194 images, COLMAP sparse reconstruction
- Submitting first GPU training job (5000 iterations)

## Stop Justification

