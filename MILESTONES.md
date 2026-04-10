# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-10 23:15] - core_claim (in progress)
- BUILD FAILED: CUDA image lacks Python (python3.12 not in repos). Fix: install python3 python3-pip python3-dev via apt-get first.
- Audited existing implementation: all Python files pass syntax checks
- All shell scripts pass bash syntax checks
- reference.json validated: 4 experiments, 12 methods
- Fixed run.sh scores.json metric names (psnr→avg_psnr, ssim→avg_ssim for validator compatibility)
- All deliverables present: briefing (4 files), method (4 files), eval (3 files), scoring (8 files)
- Data verified: Mip-NeRF360 bicycle (194 images, binary COLMAP)
- Re-submitted GPU job with corrected container.def

### [2026-04-10 19:25] - core_claim (in progress)
- Fixed container.def: removed wheels dependency, uses pure PyPI installation (torch, gsplat, pycolmap, lpips, etc.)
- Simplified setup.sh for PyPI-only environment
- Audit of train.py: MCMC sync logic, optimizer setup, rendering, pose refiner all correctly implemented
- Re-submitting GPU job with corrected container.def

### [2026-04-10 18:xx] - core_claim (from prior iterations)
- Fixed critical bugs in `method/train.py`:
  1. **MCMC optimizer desync (CRITICAL)**: After MCMC `sample_add` densification, gsplat creates NEW `nn.Parameter` objects for all Gaussians and updates MCMC optimizers, but the trainer's class attributes (`self.means`, etc.) and the Gaussian optimizer still referenced OLD Parameters. NEW Gaussians were never trained. Fix: after each MCMC step, sync class attributes to new Parameters and rebuild both Gaussian and MCMC optimizers.
  2. **Off-by-one MCMC boundaries**: Changed `>=`/`<=` to `>`/`<` to match gsplat's strict inequality checks in `MCMCStrategy.step_post_backward`.
  3. **Missing quaternion optimizer**: Added quaternions to the combined Gaussian optimizer (was only in MCMC optimizers, not in the main optimizer).
- Previous fixes (from prior sessions):
  1. `environment/container.def`: copies gsplat_repo via %files, builds gsplat from source with CUDA toolkit (fixes pure Python wheel issue)
  2. `method/data_utils.py`: fixed missing comma syntax error
- GPU job: 3R-GS training on Mip-NeRF360 bicycle scene, 5000 iterations, MLP pose refiner + MCMC 3DGS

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
