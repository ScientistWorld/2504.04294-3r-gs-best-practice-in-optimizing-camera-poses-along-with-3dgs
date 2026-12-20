# Evaluation

## Benchmark scope

The paper reports results on Tanks and Temples, Mip-NeRF360 and DTU. This gym
reproduces and scores one scene, Mip-NeRF360 `bicycle`, as the experiment
`mipnerf360_bicycle_core`: from 169 training images and an imperfect released
initialisation (MASt3R-SfM camera poses, intrinsics, pairwise correspondences,
depth maps, point cloud), reconstruct the scene and the training-camera poses.
The paper's multi-scene tables are kept in `scoring/reference.json` under
`_paper_tables` for context only; they are not scored.

## Input

`/home/user/data/downloads/bicycle/` (built by `scripts/download.sh`):

- `images_4/` — the 169 training images (1237×822, the release's factor-4 images)
- `images_train.txt` — their names; every pose array uses this order
- `mast3r/` — the released MASt3R-SfM initialisation of those images
- `intrinsics.json` — pinhole intrinsics of the full-resolution camera
  (divide `fx, fy, cx, cy` by 4 for `images_4`)

The held-out views and the reference (COLMAP) camera poses are not in this
folder; they live in `eval/`.

## Output a method must write

One directory per method, `/home/user/checkpoints/<method_name>/`, containing
`export.pt` (`torch.save` of a dict of tensors, readable with
`torch.load(weights_only=True)`):

| key | shape | meaning |
|---|---|---|
| `means` | [N, 3] | Gaussian centres, in the method's own world frame |
| `quats` | [N, 4] | rotations (w, x, y, z); normalised by the evaluator |
| `scales` | [N, 3] | axis scales, **already exponentiated** (> 0) |
| `opacities` | [N] | **already in [0, 1]** |
| `sh0` | [N, 1, 3] | degree-0 spherical-harmonic colour |
| `shN` | [N, K−1, 3] | higher SH bands, K ∈ {1, 4, 9, 16, 25} (optional) |
| `train_camtoworlds` | [169, 4, 4] | the method's final camera-to-world pose of every training image, `images_train.txt` order, OpenCV camera convention, same world frame as the Gaussians |
| `train_image_names` | list | optional; checked against `images_train.txt` if present |

The world frame, its scale and its origin are the method's choice (the
evaluator is invariant to a global similarity). Rendering uses the standard
3D Gaussian rasteriser (gsplat, classic mode, black background, the intrinsics
above). At most 16 M Gaussians and 6 GB per file.

## Metrics

All numbers are recomputed by `eval/` from `export.pt`; nothing a method writes
besides that file is read.

- **Camera registration** (scored training cameras of the slice). The method's
  camera centres are similarity-aligned (Umeyama, with scale) to the reference
  centres; then
  - `avg_rot_error`: mean rotation error (degrees), lower is better
  - `avg_ate_m`: absolute trajectory error, RMSE of centre errors (reference
    units, the paper's "m"), lower is better
  - `max_rot_error`, `max_ate_m`: the worst single camera, lower is better
- **Novel-view synthesis** (held-out views of the slice, never trained on).
  Each held-out view's reference pose is mapped into the method's frame by the
  similarity that aligns the reference poses of the scored training cameras to
  the method's poses of them. As in the paper, the pose is then refined for a
  fixed 100 steps against the held-out image with the scene frozen (Adam,
  lr 8e-4 decaying to 1 %, translation in units of the method's camera
  spread, edge-weighted L1 photometric loss). Of the 101 poses on that
  trajectory (initial pose included) the one whose rendering has the lowest
  mean squared error to the image is kept; the view is rendered there and
  compared with the image:
  - `avg_psnr` (dB), `avg_ssim` — higher is better
  - `avg_lpips` (AlexNet) — lower is better

## Slices

| slice | script | held-out views | scored training cameras | output |
|---|---|---|---|---|
| train (visible) | `scripts/evaluate_train.sh` | 13 of the official 25 | 22 (index in `images_train.txt` a multiple of 8) | `scoring/scores_train.json` |
| test (hidden) | `scripts/evaluate_test.sh` | the other 12 | the other 147 | `scoring/scores_test.json` |

Both scripts take no arguments and score every directory under
`/home/user/checkpoints/` (`CHECKPOINT_ROOT`, `OUTPUT_JSON` and `DETAILS_JSON`
may be set to score elsewhere or to dump per-view diagnostics). The output is
rebuilt on every run. `scripts/evaluate.sh` runs both and copies the test
numbers to `scoring/scores.json`.

## Failures

A method directory with a missing or unreadable `export.pt`, or one holding an
impossible value — non-finite numbers, scales ≤ 0, opacities outside [0, 1],
pose rotation blocks that are not rotations, a wrong number of poses, more than
16 M Gaussians, a degenerate camera trajectory — scores as a failed run: every
metric takes its worst value (PSNR 0, SSIM −1, LPIPS 1, rotation errors 180°,
ATE / max ATE = the spread / diameter of the reference camera centres). Pose
errors are also capped at those values.

## Compute

Scoring needs one CUDA GPU; the first run JIT-builds the rasteriser (about
3 minutes). There is no time limit in scoring. The paper's setting is a single
24 GB GPU.
