# Evaluation

## Packaged Benchmark Scope

The paper reports results across Tanks and Temples, Mip-NeRF360, and DTU, but
the current packaged reproduction target is narrower: a single-scene benchmark
named `mipnerf360_bicycle_core`. This benchmark uses the Mip-NeRF360 `bicycle`
scene with imperfect pseudo-MASt3R camera poses and compares the paper's method
against the paper's 3DGS-style baseline on held-out views.

The full-paper tables are still recorded in `scoring/reference.json` as paper
reference numbers, but the runnable environment currently aims to reproduce the
paper's central claim on this one concrete scene before expanding further.

## Metrics

### Novel View Synthesis Metrics
- **PSNR**: Pixel-level fidelity between rendered held-out views and ground truth. Higher is better.
- **SSIM**: Structural similarity between rendered held-out views and ground truth. Higher is better.
- **LPIPS**: Perceptual feature distance between rendered held-out views and ground truth. Lower is better.

### Camera Pose Metrics
- **Rotation Error** (degrees): Mean angular error between aligned predicted and ground-truth camera orientations. Lower is better.
- **ATE (Absolute Trajectory Error)** in meters: RMSE of aligned camera centers after similarity alignment. Lower is better.

Camera poses are aligned to ground truth with Procrustes-style similarity
alignment on camera centers before pose errors are reported.

## Baseline and Proposed Method

- **Baseline**: 3DGS-style optimization from the same imperfect pseudo-MASt3R initialization.
- **Proposed method**: 3R-GS with MCMC Gaussian optimization, MLP pose refinement, and correspondence-driven epipolar loss.

Both methods are trained on the same prepared scene bundle and scored through
the same evaluation script.

## Evaluation Conditions

- **Scene**: `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`
- **Split**: the fixed train/test split written into the prepared scene bundle
- **Initialization**: both methods start from the same imperfect camera poses
- **Checkpoint format**: either the local checkpoint format or the official
  3R-GS checkpoint format exported through `eval/export_official_predicted_poses.py`

## Evaluation Protocol

1. Train the baseline and the proposed method on the same prepared `bicycle` scene.
2. Evaluate each checkpoint on held-out views with `scripts/evaluate.sh`.
3. Compute PSNR, SSIM, LPIPS, rotation error, and ATE from `eval/` code only.
4. Write the results into `scoring/scores.json` under `mipnerf360_bicycle_core`.

## Paper Reference Context

The paper's broader target is the same style of comparison over multiple scenes
from Tanks and Temples, Mip-NeRF360, and DTU. Those numbers remain useful as
reference targets, but they should not be confused with the current runnable
benchmark scope until additional scenes are actually reproduced.
