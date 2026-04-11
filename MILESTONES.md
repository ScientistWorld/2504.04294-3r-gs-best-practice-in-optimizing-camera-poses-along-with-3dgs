# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-11 00:55] - method_runs
- Audited the existing 3R-GS scaffold against the paper and the official repository.
- Fixed two correctness bugs in pose optimization: the sampled render path no longer detaches pose gradients, and single-camera refinement now uses the selected camera index instead of always camera 0.
- Added the paper baseline path: direct per-camera pose optimization without MCMC or epipolar loss.
- Added a deterministic COLMAP-to-pseudo-MASt3R export for scenes without released MASt3R outputs, including perturbed initial poses, pairwise correspondences, and ground-truth poses for evaluation.
- Replaced the placeholder evaluation wrapper with a real prepared-scene evaluation path that writes protocol-compliant `scoring/scores.json`.
- Prepared the `bicycle` scene under `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`.
- Updated `scripts/run.sh` to submit a paired baseline-vs-3R-GS experiment on the prepared scene.

## Stop Justification
