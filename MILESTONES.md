# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-11 01:34] - method_runs
- Audited the official 3R-GS repository against the local trainer and confirmed the local code still follows the paper's algorithmic structure: MCMC 3DGS, MLP pose refinement, and global epipolar supervision.
- Fixed a critical pose-refiner bug where refined 4x4 camera transforms were being emitted with an invalid homogeneous bottom row instead of `[0, 0, 0, 1]`.
- Upgraded the prepared-scene evaluator to compute LPIPS when available so the reproduced score file better matches the paper's reported metrics.
- Increased the paired benchmark job budget to 1,500 iterations per run to make the next submission more informative than a pure smoke test.

### [2026-04-11 00:55] - method_runs
- Audited the existing 3R-GS scaffold against the paper and the official repository.
- Fixed two correctness bugs in pose optimization: the sampled render path no longer detaches pose gradients, and single-camera refinement now uses the selected camera index instead of always camera 0.
- Corrected the symmetric epipolar distance implementation so each induced epipolar line is evaluated on the corresponding point in the opposite image, and removed unintended confidence renormalization in the geometric loss.
- Added the paper baseline path: direct per-camera pose optimization without MCMC or epipolar loss.
- Added a deterministic COLMAP-to-pseudo-MASt3R export for scenes without released MASt3R outputs, including perturbed initial poses, pairwise correspondences, and ground-truth poses for evaluation.
- Replaced the placeholder evaluation wrapper with a real prepared-scene evaluation path that writes protocol-compliant `scoring/scores.json`.
- Prepared the `bicycle` scene under `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`.
- Aligned the runnable experiment to a paper-grounded single-scene benchmark (`mipnerf360_bicycle_core`) and filled the benchmark-facing scoring documents.

## Stop Justification
