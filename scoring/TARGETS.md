# Evaluation Targets

The current runnable targets are the single-scene core experiment
`mipnerf360_bicycle_core` and the component study `ablation_components`. Both
use the released official `bicycle` MASt3R-SfM bundle so a future scientist can
either improve the headline result directly or study which components drive it.

## Primary: mipnerf360_bicycle_core
Tests whether a method improves held-out novel view synthesis quality on a
realistic Mip-NeRF360 scene starting from imperfect camera poses.
- **Metrics**: `avg_psnr` and `avg_ssim` (higher is better)
- **How to run**: `bash scripts/reproduce.sh bicycle` or evaluate an existing
  checkpoint pair with `bash scripts/evaluate.sh`

## Constraint: mipnerf360_bicycle_core
Tests whether the same run also improves camera registration quality instead of
gaining rendering quality by drifting to worse poses.
- **Metrics**: `avg_rot_error` and `avg_ate_m` (lower is better)
- **How to run**: same evaluation command; the pose metrics are written into the
  same experiment entry in `scoring/scores.json`

## Secondary Constraint: mipnerf360_bicycle_core
Tracks perceptual image quality so improvements are not judged only on pixel
 PSNR.
- **Metrics**: `avg_lpips` (lower is better when available)
- **How to run**: same evaluation command; LPIPS is written into the same
  experiment entry in `scoring/scores.json`

## Secondary: ablation_components
Tests whether intermediate variants close the gap progressively rather than the
full result appearing only as an isolated endpoint.
- **Metrics**: `avg_psnr`, `avg_ssim`, `avg_lpips`, `avg_rot_error`,
  `avg_ate_m`
- **How to run**: submit `scripts/run.sh` with `JOB_KIND=ablation_components`
  or evaluate matching checkpoints through repeated `bash scripts/evaluate.sh`
  calls using the method names in `scoring/reference.json`
