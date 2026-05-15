# Design Notes - 3R-GS Train/Test Evaluation

## Checks Performed

- Read the train and test slice wrappers side by side and confirmed `evaluate_train.sh` calls `eval/train/evaluate_slice.py` and defaults to `scoring/scores_train.json`, while `evaluate_test.sh` calls `eval/test/evaluate_slice.py` and defaults to `scoring/scores_test.json`.
- Checked for cross-import leakage between `eval/train/` and `eval/test/`; none was found.
- Checked for early score stubs; `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Checked `scoring/reference.json` for paper-agreement metrics. The metrics measure PSNR, SSIM, LPIPS, rotation error, and ATE directly, not deviation from published numbers.
- Confirmed the local paper copy at `paper/2504.04294.md` describes the core claim as improving novel view synthesis while also improving camera pose registration from imperfect MASt3R-SfM poses.

## Changes Made

- Fixed a slice ground-truth alignment bug in both `eval/train/evaluate_slice.py` and `eval/test/evaluate_slice.py`. The wrappers replace `images_test.txt` with a train/test slice, but the previous version left the full original `pose_gt_test.npy` in place. That could pair sliced image names with the wrong held-out pose rows. Each wrapper now subsets `pose_gt_test.npy` to the exact slice image order before calling the shared evaluator.
- Completed metric metadata in `scoring/reference.json`. Every metric entry now has `higher_is_better`, `coefficient`, and `description`.
- Changed lower-is-better metric coefficients in `scoring/reference.json` to negative values, matching the benchmark convention that benefit metrics reward and constraint/error metrics penalize. This affects LPIPS, rotation error, and ATE entries.
- Clarified the `mipnerf360_bicycle_core` split description: both slices are carved from the paper's official held-out views, with interleaved frames used to detect temporal-region overfit.

## Why This Improves Anti-Shortcut Signal

The most important fix is the pose-file slicing. A future method that overfits visible views should be judged on the correct hidden held-out cameras; otherwise the test score can become noisy or misleading because image quality and pose metrics are evaluated against misaligned ground truth. Correct alignment makes a train/test gap meaningful instead of an artifact of the wrapper.

The signed coefficients also sharpen the score semantics: a method cannot improve the aggregate by increasing an error metric whose `higher_is_better` flag says the opposite. This is especially important for this paper because the scientific claim is not just higher rendering quality; it is higher rendering quality without losing camera registration.

## Runtime Concerns for Runner

- I did not run the evaluators or submit jobs in this design pass. The next runner should regenerate `scoring/scores_train.json` and `scoring/scores_test.json` and verify that the sliced `pose_gt_test.npy` lengths match the visible slice sizes: 13 train-slice held-out views and 12 test-slice held-out views.
- The current pose metrics still come from optimized training poses in `eval/run_scene_eval.py`; the refined held-out test poses are used for rendering but are not emitted as separate pose metrics. A future design pass could add held-out refined-pose metrics if top-level neutral evaluator edits are in scope.
- `scripts/run.sh` still expects pre-existing slice score files and does not enumerate arbitrary future method variants. This was already noted as an improve-mode limitation; I did not edit it because this iteration's allowed edit scope was the train/test evaluators, slice scripts, `reference.json`, and this handoff file.
- The split remains single-scene (`mipnerf360_bicycle_core`). It is useful for fast iteration, but a future broader benchmark would be harder to game if it also split another scene or a Tanks and Temples ablation target.

## Static Verification

- `bash -n scripts/evaluate_train.sh` passed.
- `bash -n scripts/evaluate_test.sh` passed.
- `python3 -m json.tool scoring/reference.json` passed.
- `jq` is not installed, so JSON syntax was checked with Python instead.
