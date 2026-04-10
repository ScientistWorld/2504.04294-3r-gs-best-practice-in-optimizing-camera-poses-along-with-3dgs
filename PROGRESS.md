# Progress

## What Works

- **Paper analysis**: Fully understood 3R-GS method (MCMC-based 3DGS + MLP pose refiner + epipolar loss)
- **Briefing files**: problem.md, evaluation.md, method.md, overview.md all written
- **Scoring**: reference.json with paper's reported numbers from all 4 tables
- **Environment**: container.def (CUDA 12.1), setup.sh with local wheels support
- **Method code**:
  - `method/data_utils.py`: SceneDataset with MASt3R and COLMAP format support
  - `method/pose_refiner.py`: MLP-based pose refiner with 6D rotation
  - `method/epipolar_loss.py`: Rendering-free epipolar distance loss
  - `method/train.py`: GaussianTrainer with full 3R-GS implementation (1145 lines)
- **Evaluation code**:
  - `eval/metrics.py`: PSNR, SSIM, LPIPS metrics
  - `eval/pose_metrics.py`: ATE, rotation error with Procrustes alignment
  - `eval/evaluate_scene.py`: Full scene evaluation pipeline
- **Shell scripts**: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh, run.sh
- **Local wheels**: Pre-downloaded all packages to /dev/shm/wheels (~820MB)

## Results

## Remaining

## Iteration 3 (audit): fixes and re-submit
- Audit found two bugs requiring fixes:
  1. `data_utils.py`: `_build_K_from_params` fallback for non-standard camera models used `(w//factor)/2` where `w` was computed as `width//factor`, but `(w//factor)//factor` would be wrong if factor were ever changed. Fixed to use `(width//factor)/2` and `(height//factor)/2` directly.
  2. `train.py`: added dimension validation after dataset creation to catch resolution mismatches.
- run.sh already correctly updated with pycolmap 4.0 API in previous iterations.
- GPU job re-submitted.

## Iteration 2 (minimax-medium): run.sh with 5000 iterations
- Updated run.sh evaluation section with pycolmap 4.0 API:
  - `Reconstruction` class instead of deprecated `SceneManager`
  - `img.cam_from_world().inverse().matrix()` instead of `img.cam_to_world.to_matrix()`
  - PINHOLE model params `[fx, fy, cx, cy]` instead of SIMPLE_PINHOLE `[f, cx, cy]`
  - Uses `images_4` directory (factor-4 downsampled) for both training and evaluation
  - Added `--resolution 4` to training command for explicitness
- All data verified: wheels (torch, gsplat, pycolmap-4.0.2, sci packages), images_4 (82 images), sparse/0 (binary COLMAP)

## Issues

### Infrastructure Issues (PARTIALLY RESOLVED)
1. **Python package installation timeout** (>60 minutes) - **RESOLVED with local wheels**
   - PyTorch (~780MB) + gsplat + dependencies now pre-downloaded to /dev/shm/wheels
   - setup.sh checks for local wheels before downloading

2. **Overlay filesystem instability** (`/scratch/gpfs`)
   - Directories created in one session get wiped between sessions
   - Overlay file disappears and reappears unpredictably
   - "locked by another process" errors when previous builds might succeed

3. **Docker Hub rate limiting**
   - "TOOMANYREQUESTS" errors when pulling from nvidia/cuda registry
   - Mitigated by pre-downloading wheels locally

4. **nvcr.io registry failures**
   - JSON parsing errors: "invalid character 's' after top-level value"
   - Avoiding nvcr.io registry by using local wheels

5. **GPFS filesystem read-only issues**
   - `/usr/local/lib/python3.10/dist-packages/` is read-only during install
   - Using --user flag to install to /home/user/.local

6. **User disk quota on /tmp**
   - Download failures due to quota exceeded
   - Using TMPDIR=/dev/shm and wget for direct downloads

### Deviations from Paper

- **Using COLMAP poses as input** instead of MASt3R-SfM poses
  - Rationale: MASt3R model download may fail; COLMAP poses are acceptable for validating joint optimization framework
  - Impact: Gap between 3R-GS and baseline may be smaller than paper claims

- **Using fewer training iterations (3000 vs 30000)**
  - Rationale: Faster validation while avoiding GPU budget exhaustion
  - Impact: Quality will be lower but should still demonstrate method works

- **Using single scene (Mip-NeRF360 bicycle) instead of all 12 scenes**
  - Rationale: Validate core concept before full-scale run

## Implementation Notes

### Key Design Decisions
1. Used gsplat's MCMCStrategy directly rather than reimplementing MCMC sampling
2. MLP pose refiner uses 6D rotation representation (Zhou et al.) for smooth optimization
3. Epipolar loss uses symmetric distance formula with all image pairs per step
4. Training uses single image per iteration (matching paper's approach)
5. Background tensor shape: `[B, C, H, W, D]` for gsplat rasterization

### gsplat API Notes
- `rasterization()` with `packed=False` returns `[B, C, H, W, D]` for colors
- `packed=False` with C=1 gives `[1, 1, H, W, 3]` → squeeze twice to get `[H, W, 3]`
- `backgrounds` parameter is `[B, C, H, W, D]` format: `[H, W, 3]`
- `MCMCStrategy.step_post_backward()` requires params and optimizers as DICTs (not lists), with keys {"means", "scales", "opacities", "colors", "quats"}
- `opacity_threshold` for density control during MCMC densification

### COLMAP Format Compatibility
- Binary COLMAP (pycolmap) via `_load_colmap_binary()`
- Text COLMAP via `_load_colmap_text()` (images.txt/cameras.txt format)
- Mip-NeRF360 uses binary COLMAP
- Both formats produce camtoworlds [N,4,4] - need to invert to viewmats for gsplat

### Local Wheels Strategy
- Pre-downloaded all packages to /dev/shm/wheels (tmpfs, 504G available)
- setup.sh checks for local wheels before downloading from PyPI
- Eliminates network timeout issues during container setup
- Wheels must be re-downloaded if /dev/shm is cleared (reboot)
