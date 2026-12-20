> **Historical (written before the hardening iteration).** The evaluator, data layout, scripts and
> scores described below were replaced; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Design Notes - 3R-GS Train/Test Evaluation

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval/train/evaluate_slice.py` and defaults to `scoring/scores_train.json`; test calls `eval/test/evaluate_slice.py` and defaults to `scoring/scores_test.json`.
- Read both slice wrappers and confirmed they carve the split from the paper's official held-out image list rather than from the paper's training images.
- Checked for direct train/test cross-import leakage. The slice wrappers do not import from each other; both call the neutral evaluator under `eval/`.
- Checked `scoring/reference.json` for paper-agreement metrics. The active metrics measure PSNR, SSIM, LPIPS, rotation error, and ATE directly; none reward closeness to a published value.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- The paper markdown path provided in the prompt was not present on disk during this pass, so metric-choice review was based on the existing reference metadata and evaluator implementation.

## Changes Made

- Added checkpoint auto-discovery mode to both slice scripts. Running `SCENE_DIR=/path/to/scene bash scripts/evaluate_train.sh` or `SCENE_DIR=/path/to/scene bash scripts/evaluate_test.sh` now enumerates checkpoints under `CHECKPOINT_ROOT` with `CHECKPOINT_GLOB`, infers method names from result directories, and scores every discovered method. The previous explicit single-checkpoint interface still works.
- Kept train and test discovery symmetric: same default experiment name, same checkpoint search controls, different evaluator folder and different output JSON.
- Left the existing sliced pose-ground-truth alignment in place. Each wrapper subsets `pose_gt_test.npy` to the exact slice image order before invoking the shared evaluator.

## Why This Improves Anti-Shortcut Signal

The main improvement is removing the single hardwired method path from the slice scripts. A future improve-mode agent can create a new checkpoint directory and have both train and held-out test scored through the same interface, instead of relying on a caller to manually pass one method name and one checkpoint. That makes the harness less likely to report stale numbers for the original reproduction when a future method variant exists on disk.

The existing interleaved held-out-view split remains appropriate for the current single-scene core claim: the visible train slice and hidden test slice have similar scale and temporal coverage, while the hidden frames still catch overfit to specific held-out views.

## Runtime Concerns for Runner

- I did not run evaluators, render images, or submit jobs in this design pass.
- The evaluator still computes pose metrics from optimized training poses, so those pose metrics will be identical across train/test for a fixed checkpoint. That is a useful registration constraint but not a train/test gap signal. A future design pass with permission to edit the neutral evaluator should add held-out refined-pose metrics.
- Auto-discovery defaults to `/home/user/checkpoints` and `ckpts/ckpt_*_rank0.pt`, matching the released 3R-GS trainer outputs. If a future method writes another checkpoint layout, the runner should set `CHECKPOINT_ROOT` and `CHECKPOINT_GLOB`.
- The split remains single-scene (`mipnerf360_bicycle_core`). It is fast, but a broader gym would be harder to game if a future iteration adds another scene or an additional property-specific split.

## Static Verification

- `bash -n scripts/evaluate_train.sh` passed.
- `bash -n scripts/evaluate_test.sh` passed.
- `python3 -m json.tool scoring/reference.json` passed.
