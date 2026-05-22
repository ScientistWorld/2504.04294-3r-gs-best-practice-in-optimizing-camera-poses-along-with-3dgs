# Evaluation

## Packaged Benchmark Scope

The paper reports results across Tanks and Temples, Mip-NeRF360, and DTU. The
current packaged runnable benchmark is narrower: a single-scene benchmark named
`mipnerf360_bicycle_core`. It uses the Mip-NeRF360 `bicycle` scene with an
imperfect released initialization bundle and scores held-out rendering quality
plus recovered training-pose accuracy.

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

## Evaluation Conditions

- **Scene**: `/home/user/data/downloads/mipnerf360_official/bicycle`
- **Split**: the fixed `images_train.txt` and `images_test.txt` files shipped
  with the scene bundle
- **Initialization**: methods should use the provided imperfect camera
  initialization bundled with the scene
- **Checkpoint format**: any checkpoint format that `eval/` can read and map to
  rendered views plus optimized training poses
- **Score output**: results are written to `scoring/scores.json` under the
  experiment name `mipnerf360_bicycle_core`

## Evaluation Protocol

1. Train a method on the fixed `bicycle` scene using the provided train split
   and imperfect initialization bundle.
2. Run `scripts/evaluate.sh` on the resulting checkpoint and the same scene
   directory.
3. Compute PSNR, SSIM, LPIPS, rotation error, and ATE using code in `eval/`
   only.
4. Write the results into `scoring/scores.json` under
   `mipnerf360_bicycle_core`.

## Paper Reference Context

The paper's broader target is the same style of comparison over multiple scenes
from Tanks and Temples, Mip-NeRF360, and DTU. Those numbers remain useful as
reference targets, but they should not be confused with the current runnable
benchmark scope until additional scenes are actually reproduced.
