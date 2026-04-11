# Scientist Constraints

## Data
Use the provided Mip-NeRF360 `bicycle` scene and the prepared pseudo-MASt3R
bundle at `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`. The benchmark
is specifically about improving joint optimization under imperfect pose
initialization on this scene. Do not swap in another scene, another split, or a
 different correspondence source when claiming improvement on
 `mipnerf360_bicycle_core`.

## Split
Use the same view split encoded by the current scripts: training images are the
 first 80% of the ordered camera list and evaluation is on the held-out 20%.
 Changing the split would change task difficulty and invalidate direct
 comparison.

## Representation
Keep the scene representation in the 3D Gaussian Splatting family. The paper’s
 contribution is about how Gaussians and poses are jointly optimized, not about
 replacing the representation with a NeRF, mesh, point cloud, or diffusion
 model.

## Initialization
Start from the same imperfect camera initialization regime. You may improve how
 pose refinement is performed, but you may not replace the benchmark with
 ground-truth poses or a different external pose estimator at evaluation time.

## Evaluation Protocol
Use `scripts/evaluate.sh` without modifying metric definitions or how pose
 alignment is computed. Improvements must come from better training or model
 design, not from changing the scoring rule.

## Compliance Checklist
- [ ] Used `/home/user/data/3rgs_prepared/bicycle_factor4_seed0` as the scene input
- [ ] Kept the default train/test split used by the provided scripts
- [ ] Stayed within a 3D Gaussian Splatting style representation
- [ ] Did not replace the imperfect initial poses with ground-truth or a new external estimator
- [ ] Reported results through `scripts/evaluate.sh` and `scoring/scores.json`
