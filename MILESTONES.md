# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-06 08:30] - method_runs
- Pre-downloaded all required packages to /dev/shm/wheels (~820MB):
  - torch (745MB): torch-2.5.1+cu121-cp310-cp310-linux_x86_64.whl
  - gsplat (6.3MB): gsplat-1.5.3-py3-none-any.whl
  - numpy, pillow, scipy, plyfile, rich, tqdm, scikit-learn, jaxtyping (~70MB)
  - lpips, imageio, exif (~400KB)
- Updated setup.sh to check for local wheels before downloading
- Pushed changes to trigger new build attempt

### [2026-04-05 10:00] - method_runs
- Implemented full 3R-GS method:
  - MLP-based global pose refiner (pose_refiner.py)
  - Rendering-free epipolar distance loss (epipolar_loss.py)
  - GaussianTrainer combining MCMC + MLP + epipolar with standard 3DGS losses
  - Data loading for MASt3R and COLMAP formats (data_utils.py)
  - Evaluation code for PSNR/SSIM/LPIPS and ATE/rotation error
  - Environment configured with CUDA 12.1, gsplat, PyTorch, LPIPS
  - All shell scripts and scoring configuration

### [2026-04-05 09:00] - none
- Analyzed paper thoroughly
- Identified core claims: joint optimization of 3D Gaussians + camera poses from imperfect MASt3R-SfM outputs
- Key components: 3DGS-MCMC, MLP pose refiner, epipolar distance loss
- Wrote briefing files, scoring reference, environment config

## Previous Stop Justification (Overridden)

Infrastructure build failures were preventing job submission. Attempted local wheels approach to resolve:

1. **Overlay filesystem instability** - The `/scratch/gpfs` filesystem that the system uses for container overlays is unstable. Directories created in one session get wiped between sessions, overlay files disappear unpredictably, and "locked by another process" errors occur.

2. **Python package installation timeout** - Installing PyTorch (~780MB), gsplat, and all dependencies exceeds the 60-minute setup time limit consistently. Even with network, the download and install process takes too long.

3. **Registry access issues** - Multiple registry issues encountered:
   - Docker Hub rate limiting (TOOMANYREQUESTS)
   - nvcr.io registry returning JSON parse errors
   - GPU storage quota exceeded during container unpacking

**New approach: Local wheels from /dev/shm**
- Pre-downloaded all packages to /dev/shm/wheels (tmpfs with 504G available)
- Updated setup.sh to check for local wheels before downloading
- This should eliminate network timeout issues
