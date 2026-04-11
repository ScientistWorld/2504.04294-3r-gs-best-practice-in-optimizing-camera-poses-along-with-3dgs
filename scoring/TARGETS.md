# Evaluation Targets

The current runnable target is the single-scene experiment `mipnerf360_bicycle_core`.
It is a scaled-down but paper-grounded benchmark built from the bicycle row of
Tables 1 and 2.

## Primary: mipnerf360_bicycle_core
Tests whether joint optimization improves novel view synthesis quality on a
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
Tracks perceptual image quality and model size so improvements are not judged
 only on pixel PSNR.
- **Metrics**: `avg_lpips` (lower is better when available) and `num_gaussians`
- **How to run**: same evaluation command; LPIPS is reference-only for now,
  while `num_gaussians` is always reported from the checkpoint
