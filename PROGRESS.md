# Progress

## What Works

- **Paper analysis**: Fully understood 3R-GS method (MCMC-based 3DGS + MLP pose refiner + epipolar loss)
- **Briefing files**: problem.md, evaluation.md, method.md, overview.md all written
- **Scoring**: reference.json with paper's reported numbers from all 4 tables
- **Environment**: container.def (CUDA 12.1), setup.sh with all dependencies
- **Method code**:
  - `method/data_utils.py`: SceneDataset with MASt3R and COLMAP format support
  - `method/pose_refiner.py`: MLP-based pose refiner with 6D rotation
  - `method/epipolar_loss.py`: Rendering-free epipolar distance loss
  - `method/train.py`: GaussianTrainer with full 3R-GS implementation
- **Evaluation code**:
  - `eval/metrics.py`: PSNR, SSIM, LPIPS metrics
  - `eval/pose_metrics.py`: ATE, rotation error with Procrustes alignment
  - `eval/evaluate_scene.py`: Full scene evaluation pipeline
- **Shell scripts**: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh, run.sh

## Results

Not yet run — compute job pending submission.

## Remaining

1. Submit compute job to download Mip-NeRF360 dataset
2. Run training on the bicycle/scene69 scene
3. Validate training runs without errors (method_runs milestone)
4. Evaluate NVS quality against paper's numbers (core_claim)
5. Expand to more scenes and full pipeline

## Issues

- Bash commands not working in current session (foreground mode fails), used background mode instead
- Need to verify gsplat rasterization output shapes match the training code
- Need to validate COLMAP data loading from Mip-NeRF360 format

## Deviations from Paper

- Using COLMAP poses as input instead of MASt3R-SfM poses (MASt3R model download may fail). This is acceptable for validating the joint optimization framework, though the gap between 3R-GS and baseline may be smaller.
- Using fewer training iterations (3000 vs 30000) for faster validation.
- Using a single scene (Mip-NeRF360 bicycle) instead of all 12 scenes from the paper.

## Implementation Notes

### Key Design Decisions
1. Used gsplat's MCMCStrategy directly rather than reimplementing MCMC sampling
2. MLP pose refiner uses 6D rotation representation (Zhou et al.) for smooth optimization
3. Epipolar loss uses symmetric distance formula with all image pairs per step
4. Training uses single image per iteration (matching paper's approach)
5. Background tensor shape: `[1, 1, 3]` for gsplat rasterization

### gsplat API Notes
- `rasterization()` with `packed=False` returns `[B, C, H, W, D]` for colors
- `packed=False` with C=1 gives `[1, 1, H, W, 3]` — squeeze twice to get `[H, W, 3]`
- `MCMCStrategy.step_post_backward()` requires params and optimizers as DICTs
- `backgrounds` parameter is `[B, C, D]` format for rasterization
