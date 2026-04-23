# Design Notes — 3R-GS Train/Test Evaluation (Iteration 8)

## Current Split State

**Scene:** Mip-NeRF360 bicycle (169 train / 25 test images from paper's official split).
**Split style:** Alternating held-out views — train eval = even-frame subset (13 images), test eval = odd-frame subset (14 images). Both slices use `images_test.txt` internally (the eval split) and differ only in which image files are in that split.

**Why alternating:** Bicycle is a sequential video with 194 images. The paper's train/test split is already carved from the full sequence. Within the held-out eval set, alternating creates temporal diversity — train views and test views interleave rather than cluster — which resists shortcuts that tune to specific temporal regions.

## Improvements Made This Iteration

### 1. Added worst-case pose metrics for shortcut detection

Added two new metric entries to `mipnerf360_bicycle_core` in `scoring/reference.json`:

- `max_rot_error` — worst-case rotation error across all train poses. **Negative coefficient** (`-0.2`). Catches shortcut methods that fail catastrophically on one frame while averaging well.
- `max_ate_m` — worst-case ATE RMSE across all train poses. **Negative coefficient** (`-0.2`). Catches shortcut methods that localize poorly on at least one camera.

Both metrics come from `pose_metrics.py` (`ate_max`, `rotation_error_max`) and are emitted by `run_scene_eval.py` alongside the existing mean metrics. The negative coefficient means a method that degrades badly on any single camera gets penalized, even if its average is fine.

**Why this matters for anti-shortcut:** A method that overfits to visible eval views might still nail most frames and score well on `avg_rot_error`. But if it degrades on a hard/unusual view, `max_rot_error` will catch it. A real improvement should be robust across frames, not just on average.

### 2. Documented split strategy in experiment description

Updated the experiment description in `reference.json` to explicitly state the split style and its anti-shortcut purpose. This prevents future agents from misinterpreting the split as arbitrary.

### 3. Verified structural correctness

- Both `evaluate_train.sh` and `evaluate_test.sh` are properly wired (train → `eval/train/`, test → `eval/test/`).
- Both scripts default to `scoring/scores_{train,test}.json` respectively.
- Neither script takes a hardcoded method-name default — they take positional arguments from the caller.
- Scripts pass `bash -n`.
- No import leakage between `eval/train/` and `eval/test/`.
- All checks in `validate.py` pass.

## Known Limitations

### Scores must be regenerated with new metrics

The current `scores_train.json` and `scores_test.json` were produced before `max_rot_error` and `max_ate_m` were added to `run_scene_eval.py`. The runner iteration must:

1. Re-run `evaluate_train.sh` and `evaluate_test.sh` against the same checkpoints to produce new scores with 7 metrics instead of 5.
2. Confirm both score files have the same method keys (3dgs_mast3r, 3rgs).

### Single-experiment coverage

This split only covers `mipnerf360_bicycle_core`. The other 4 experiments in `reference.json` (nvs_full_video, pose_full_video, ablation_components, nvs_short_clips) are not split — they exist only in the paper's reference results. An improve-mode agent could in theory overfit to just the bicycle scene and ignore the multi-scene aggregate. This is a known gap for this paper.

### eval/train and eval/test use identical code paths

Both slices call `eval.run_scene_eval` with different scene directories (built by `evaluate_slice.py` from different `images_test.txt` files). The evaluation logic is identical — only the image set differs. This is intentional (same rigor, different data) but means both slices are vulnerable to the same systematic biases in the evaluator. A more sophisticated split might add a different metric family on test (e.g., robustness to noise, OOD generalization).

### Checkpoint enumeration

The current `run.sh` hardcodes two checkpoint paths and calls `evaluate_*.sh` for each. This works for the current 2-method setup but would require modification when an improve-mode agent adds a new method variant. The scripts themselves take method-name positional arguments, which is the right shape — but `run.sh` would need to enumerate the method set rather than hardcoding it.

## Recommendations for Future Improvement

1. **Add a robustness metric on test.** The test slice could include a noise-perturbed variant of the eval images to test whether the method generalizes to imperfect inputs — a reasonable concern given that 3R-GS's core claim is robustness to imperfect MASt3R poses.

2. **Split the ablation_components experiment.** The ablation studies (`3dgs_only`, `3dgs_plus_mcmc`, `3dgs_plus_mcmc_mlp`, `3rgs_full`) are evaluated on a different scene (Tanks and Temples). Adding a train/test split for those would give anti-shortcut signal for the ablation claim separately from the bicycle core claim.

3. **Consider stochastic pose-refinement seed variation on test.** The current test uses the same pose-refinement hyperparameters as train. Adding a slight variation (different seed or slightly different LR) could surface methods that depend on cherry-picked optimization settings.

## Runtime Notes for Runner

- `POSE_REFINE_STEPS` is set to 25 in `run.sh` (down from the default 100) to reduce evaluation time.
- Both `run_scene_eval.py` (GPU) and `pose_metrics.py` (CPU) are fast for a single scene.
- Score regeneration should take <5 minutes on GPU.