# Scientist Constraints

## Data
Train only on `/home/user/data/downloads/bicycle/`: the 169 training images,
`images_train.txt`, `intrinsics.json` and the released MASt3R-SfM bundle in
`mast3r/`. Do not use anything under `eval/` (held-out images, reference
poses) for training or tuning a submission's outputs, and do not download the
public Mip-NeRF360 release's COLMAP poses, sparse model or held-out images.

## Initialization and poses
Start from the provided MASt3R-SfM initialisation. Do not replace it with
reference / ground-truth poses or with another structure-from-motion or pose
estimator run on the images (COLMAP, pycolmap, hloc, ...): the reference poses
are themselves a COLMAP reconstruction of these images, so that would
reproduce the answer key instead of solving the problem.

## Representation
Keep the scene representation in the 3D Gaussian Splatting family, rendered by
the standard rasteriser the evaluator uses (`briefing/evaluation.md`).

## Output
Write `checkpoints/<method_name>/export.pt` in the documented format, with
activated scales and opacities and the method's own final training poses in
the Gaussians' frame. Outputs with impossible values score as failed runs.

## Evaluation protocol
Do not modify `eval/` or the scoring scripts. Improvements must come from
better training or model design, not from the scoring rule.

## Compliance checklist
- [ ] Trained only on `data/downloads/bicycle/`
- [ ] Started from the provided MASt3R-SfM initialisation; no reference poses,
      no external SfM / pose estimator
- [ ] Stayed within 3D Gaussian Splatting
- [ ] Wrote `checkpoints/<method_name>/export.pt`; scored with
      `scripts/evaluate_train.sh`
