# Evaluation Targets

One scored experiment, `mipnerf360_bicycle_core` (weight 1.0). All seven
metrics are written to the same entry of `scoring/scores_train.json` (visible
slice, `bash scripts/evaluate_train.sh`) and `scoring/scores_test.json`
(hidden test, `bash scripts/evaluate_test.sh`); both score every method under
`checkpoints/`.

## Primary (benefit): novel-view synthesis
Rendering quality of held-out views after the fixed test-time pose refinement.
- **Metrics**: `avg_psnr` (primary, coefficient 1.0), `avg_ssim` (0.4), higher
  is better; `avg_lpips` (−0.4), lower is better.
- **Paper (bicycle)**: 3R-GS 24.89 / 0.727 / 0.252 vs 3DGS + MASt3R-SfM
  17.52 / 0.303 / 0.567.

## Constraint: camera registration
The same run's optimised training-camera poses must stay (or become) accurate.
- **Metrics**: `avg_rot_error` (−0.6), `avg_ate_m` (−0.4), `max_rot_error`
  (−0.2), `max_ate_m` (−0.2), all lower is better.
- **Paper (bicycle)**: 3R-GS 0.09° / 0.013 vs 3DGS + MASt3R-SfM 1.07° / 0.034
  (no paper value for the two max metrics).

## How to run
`bash scripts/reproduce.sh` (inside the job container) trains the reproduced
method and the baseline and scores both slices. Any other method only has to
write `checkpoints/<name>/export.pt` (format in `briefing/evaluation.md`).
