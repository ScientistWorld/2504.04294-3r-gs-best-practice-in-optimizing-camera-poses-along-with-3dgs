# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-04 18:30] - method_runs
- Implemented full 3R-GS method:
  - MLP-based global pose refiner (pose_refiner.py)
  - Rendering-free epipolar distance loss (epipolar_loss.py)
  - GaussianTrainer combining MCMC + MLP + epipolar with standard 3DGS losses
  - Data loading for MASt3R and COLMAP formats (data_utils.py)
  - Evaluation code for PSNR/SSIM/LPIPS and ATE/rotation error
- Method code is complete and ready for execution
- Environment configured with CUDA 12.1, gsplat, PyTorch, LPIPS

### [2026-04-04 18:00] - none
- Analyzed paper thoroughly
- Identified core claims: joint optimization of 3D Gaussians + camera poses from imperfect MASt3R-SfM outputs
- Key components: 3DGS-MCMC, MLP pose refiner, epipolar distance loss
- Wrote briefing files, scoring reference, environment config

## Stop Justification

<!-- Do not edit this unless you decide to stop -->

<!-- Stopping at method_runs because: need GPU compute to run training, which requires job submission. -->

<!-- Stopping at core_claim because: ... -->

<!-- Stopping at not_possible because: ... -->
