# Scientist Constraints

## Data
Use the provided Mip-NeRF360 `bicycle` scene and the released MASt3R-SfM bundle
at `/home/user/data/downloads/mipnerf360_official/bicycle`. The benchmark is
specifically about improving joint optimization under imperfect pose
initialization on this scene. Do not swap in another scene, another split, or a
different correspondence source when claiming improvement on
`mipnerf360_bicycle_core`.

## Split
Use the explicit split files shipped with the released bundle:
`images_train.txt` for training views and `images_test.txt` for held-out views.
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
- [ ] Used `/home/user/data/downloads/mipnerf360_official/bicycle` as the scene input
- [ ] Kept the released `images_train.txt` / `images_test.txt` split
- [ ] Stayed within a 3D Gaussian Splatting style representation
- [ ] Did not replace the imperfect initial poses with ground-truth or a new external estimator
- [ ] Reported results through `scripts/evaluate.sh` and `scoring/scores.json`
