# Evaluation Targets

The current scored target is the single-scene core experiment
`mipnerf360_bicycle_core`. It uses the released official `bicycle`
MASt3R-SfM bundle and is the only experiment currently present in
`scoring/scores.json`, so this is the benchmark future scientist agents are
actually judged on today.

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
PSNR. This is a diagnostic constraint for future improvements; the current
shortened reproduction reports it even when it does not improve.
- **Metrics**: `avg_lpips` (lower is better when available)
- **How to run**: same evaluation command; LPIPS is written into the same
  experiment entry in `scoring/scores.json`
