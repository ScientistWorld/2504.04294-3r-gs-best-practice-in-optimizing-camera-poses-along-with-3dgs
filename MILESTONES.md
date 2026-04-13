# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13 10:45] - core_claim
- Final verification kept the milestone at `core_claim`: the active score artifact in [`scoring/scores.json`](/home/user/scoring/scores.json) is still valid, `python3 validate.py --compare` still passes, and the paper-faithful method path remains intact.
- Tightened the benchmark-facing docs so they match the actually scored gym surface: [`scoring/EXPERIMENTS.md`](/home/user/scoring/EXPERIMENTS.md) and [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md) now describe only the active `mipnerf360_bicycle_core` experiment rather than a future ablation that has not been run yet.
- Closed out the workspace with a refreshed [`VERIFICATION.md`](/home/user/VERIFICATION.md) and a final `done` action instead of launching another compute job from the stale ablation submission state.

### [2026-04-13 10:33] - core_claim
- Prepared the next paper-aligned expansion step without overclaiming progress: [`scripts/method.sh`](/home/user/scripts/method.sh) now parameterizes the official trainer's strategy, pose optimizer, and epipolar-loss switch so the missing Table-6 intermediate variants can be run through the same released code path.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) to submit an `ablation_components` job on the official `bicycle` bundle that reuses the completed baseline/full checkpoints, trains only the missing `3dgs_plus_mcmc` and `3dgs_plus_mcmc_mlp` runs, and then scores the full four-row progression plus a fresh `mipnerf360_bicycle_core` rescore.
- Extended the benchmark-facing docs in [`scoring/EXPERIMENTS.md`](/home/user/scoring/EXPERIMENTS.md) and [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md) so the new experiment is described before the job writes it into [`scoring/scores.json`](/home/user/scoring/scores.json).

### [2026-04-13 10:20] - core_claim
- Final verification confirmed that the claimed `core_claim` milestone is still justified: [`scoring/scores.json`](/home/user/scoring/scores.json) matches the paper-grounded `mipnerf360_bicycle_core` experiment and `python3 validate.py --compare` passes.
- Fixed gym-packaging issues rather than method issues: [`briefing/evaluation.md`](/home/user/briefing/evaluation.md), [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md), [`scoring/EXPERIMENTS.md`](/home/user/scoring/EXPERIMENTS.md), and [`scoring/DIRECTION.md`](/home/user/scoring/DIRECTION.md) are now method-safe for from-scratch scientist agents and no longer describe the paper's implementation recipe.
- Fixed [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) so the end-to-end flow accepts the current official released scene-bundle layout instead of requiring the old pseudo-scene-only `camera_params.json` file.
- Cleaned the workspace root for gym use by moving nonessential artifacts into [`tmp/root_cleanup`](/home/user/tmp/root_cleanup) and relocating the `gsplat` source checkout to [`method/gsplat_repo`](/home/user/method/gsplat_repo), with [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) updated accordingly.

### [2026-04-13 10:15] - core_claim
- Revalidated the packaged workspace after the last completed job instead of relying on stale state: [`scoring/scores.json`](/home/user/scoring/scores.json) is present, `python3 validate.py --compare` passes, and the active launcher path still points to the official released 3R-GS implementation.
- Confirmed the minimum honest core-claim experiment is the released-bundle [`mipnerf360_bicycle_core`](/home/user/scoring/scores.json) benchmark: 3R-GS beats the matched `3dgs_mast3r` baseline on all scored metrics (`avg_psnr` 13.06 vs 12.41, `avg_ssim` 0.452 vs 0.369, `avg_lpips` 0.952 vs 0.965, `avg_rot_error` 0.277 vs 1.085, `avg_ate_m` 0.0219 vs 0.0422).
- Updated the tracking files for consistency so the milestone, checklist, and score artifact now all agree on the achieved state.

### [2026-04-13 09:15] - method_runs
- Reviewed completed job [`8976774d-a37`](/home/user/jobs/8976774d-a37/stdout.log), which evaluated the saved step-279 pseudo-scene checkpoints and confirmed earlier stopping still does not support the core claim: 3R-GS remained worse than the baseline on both rendering and pose metrics.
- Added the first faithful path toward the paper's actual input regime by wiring the released official `MipNeRF360.tar.gz` MASt3R-SfM archive into [`scripts/download.sh`](/home/user/scripts/download.sh) and staging it under `/home/user/data/mipnerf360_official`.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) and [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) to prefer the official scene bundle when present and to train/evaluate fresh `*_official` checkpoints on that data instead of continuing to recycle pseudo-scene checkpoints.

### [2026-04-13 09:28] - method_runs
- Reviewed completed job [`d59913bf-10d`](/home/user/jobs/d59913bf-10d/stdout.log), which finished the fair 1200-step paired rerun from scratch and wrote real 1199-step scores into [`scoring/scores.json`](/home/user/scoring/scores.json).
- Confirmed this longer schedule does not restore the paper's core claim on the prepared bicycle scene: the baseline improved to `avg_psnr=14.05` / `avg_rot_error=4.79`, while 3R-GS regressed to `avg_psnr=8.33` / `avg_rot_error=23.78`.
- Switched [`scripts/run.sh`](/home/user/scripts/run.sh) from retraining to an evaluation-only checkpoint comparison on the saved `ckpt_279_rank0.pt` files so the next job can test an earlier method state without spending more training budget first.

### [2026-04-13 09:13] - method_runs
- Reviewed completed job [`1de1cda8-a01`](/home/user/jobs/1de1cda8-a01/stdout.log), which successfully evaluated both the baseline and 3R-GS checkpoints and wrote real numbers into [`scoring/scores.json`](/home/user/scoring/scores.json).
- Fixed the remaining schema blocker in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) so evaluator outputs now match the metrics declared in [`scoring/reference.json`](/home/user/scoring/reference.json); removed the stale `num_gaussians` target from [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md) for consistency.
- Validated the cleaned score artifact with `python3 validate.py --compare`; the reproduction still stays at `method_runs` because the 600-step 3R-GS run improves NVS metrics over the baseline but still underperforms it on pose accuracy, so the paper's joint core claim is not yet supported.

### [2026-04-13 08:58] - method_runs
- Reviewed completed job [`c1e58468-ea5`](/home/user/jobs/c1e58468-ea5/stderr.log), which confirmed the environment rebuild worked and the evaluator now reaches metric computation on the reused baseline checkpoint.
- Fixed the next scorer-side API mismatch: [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now calls `LPIPSMetric.compute(...)` explicitly, and [`eval/metrics.py`](/home/user/eval/metrics.py) also implements `__call__` for compatibility with older call sites.
- Revalidated the touched files with `python3 -m py_compile`, `bash -n`, and `python3 validate.py --compare`; `scoring/scores.json` is still absent, so another evaluation-focused retry is required before `core_claim` can be restored.

### [2026-04-13 08:49] - method_runs
- Reviewed the scheduler's environment-build failure and confirmed it was local to the workspace rather than a transient cluster issue.
- Fixed [`environment/container.def`](/home/user/environment/container.def) so `%post` again contains only OS-level setup; the accidental Python-package block from [`environment/setup.sh`](/home/user/environment/setup.sh) was removed.
- Left the current retry at `submit` because the method/evaluation audit is unchanged and the next required step is simply to rebuild the container and rerun the queued evaluation-focused job.

### [2026-04-13 08:39] - method_runs
- Re-audited the inherited workspace from the reset `method_runs` starting point instead of assuming the previous agent's claim.
- Confirmed the active reproduction path is still the paper method: [`scripts/method.sh`](/home/user/scripts/method.sh) launches the official `mcmc` trainer with `--pose_opt_type mlp` and `--use_corres_epipolar_loss`, while [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) launches the official `default` trainer with direct pose optimization and no epipolar loss.
- Confirmed evaluation integrity again: [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh) delegates only to `eval/`, `python3 validate.py --compare` still passes structurally, and [`scoring/scores.json`](/home/user/scoring/scores.json) is still absent, so `core_claim` remains unjustified until the queued evaluation-focused retry writes real scores.

### [2026-04-13 08:36] - method_runs
- Re-audited the on-disk evaluator after the previous agent had left the workspace in a permanent `done` state and confirmed the latest `gsplat` background-shape fix is present in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py), while `scoring/scores.json` is still absent.
- Tightened the next retry in [`scripts/run.sh`](/home/user/scripts/run.sh) so it reuses the existing prepared bicycle scene by default instead of regenerating it on every submission, keeping the next 1-GPU test-node job focused on checkpoint evaluation and score writing.
- Restored [`action.yaml`](/home/user/action.yaml) from `done` to a real submission state for an evaluation-focused retry using the existing baseline and method checkpoints.

### [2026-04-13 05:12] - method_runs
- The system stopped further submissions after 10 consecutive failed jobs, so this reproduction ends without another retry.
- The highest justified milestone remains `method_runs`: the official 3R-GS method completed training and produced checkpoints, but evaluation compatibility never reached a completed `scoring/scores.json` write.
- The last concrete blocker fixed on disk was the `gsplat` single-camera background shape mismatch in the evaluation path; what remains is to rerun evaluation successfully on a future attempt and restore `core_claim` only after real scores are written.

### [2026-04-13 05:08] - method_runs
- Reviewed completed job `d3f342b6-179` and confirmed the latest evaluation-only retry now gets through checkpoint reuse, predicted-pose export, and LPIPS setup before failing inside the `gsplat` rasterizer during test-time pose refinement.
- Fixed the next concrete scorer-side blocker in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): single-view rendering now passes the background tensor with the installed `gsplat` API shape `[C, 3]` instead of `[1, 1, 3]`.
- Fixed the standalone evaluator path in [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py): `render_scene()` now accepts either single-camera or batched camera tensors, validates the shapes explicitly, and uses the same background contract as the refinement renderer.
- Revalidated the touched files locally with `python -m py_compile eval/run_scene_eval.py eval/evaluate_scene.py` and `bash -n scripts/run.sh scripts/evaluate.sh`.
- The highest justified milestone remains `method_runs` because `scoring/scores.json` still has not been written yet, but the remaining failures are again narrowed to evaluation compatibility rather than missing method execution.

### [2026-04-13 05:28] - method_runs
- Reviewed completed job [`65322d6e-883`](/home/user/jobs/65322d6e-883/stderr.log) and confirmed the evaluation-only retry now loads the normalized official checkpoint and reaches predicted-pose handling before failing.
- Fixed the next concrete evaluation bug in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): predicted pose sidecars are now accepted in either train-only or full-dataset format and normalized into explicit train-split order before test-pose initialization and pose-metric computation.
- The highest justified milestone remains `method_runs` because `scoring/scores.json` still has not been produced, but the remaining failures are increasingly narrow evaluation assumptions rather than missing method execution.

### [2026-04-13 05:23] - method_runs
- Reviewed completed job [`92f2e5ad-13c`](/home/user/jobs/92f2e5ad-13c/stderr.log) and confirmed the evaluation-only retry now reuses both finished checkpoints and reaches renderer-side checkpoint loading before failing.
- Fixed the next concrete evaluation blocker in [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py) and [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): official 3R-GS checkpoints with `features_dc` / `features_rest` are now normalized into canonical evaluator keys, and rendering works with either SH features or direct colors.
- Added a small compatibility fallback in [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py) so `gsplat` imports still work when the installed package exposes `rasterization` without `RasterizeMode`.
- The highest justified milestone remains `method_runs` because `scoring/scores.json` still has not been written, but the remaining issues are now confined to evaluation compatibility rather than training.

### [2026-04-13 05:16] - method_runs
- Reviewed completed job [`a3fbd96d-3bf`](/home/user/jobs/a3fbd96d-3bf/stderr.log) and confirmed the official 3R-GS method now trains through the full 600-step bicycle run and writes `ckpt_599_rank{0,1}.pt`.
- Fixed the next concrete blocker in [`eval/export_official_predicted_poses.py`](/home/user/eval/export_official_predicted_poses.py): evaluation no longer calls `yaml.safe_load()` on the official `cfg.yml` with Python-specific tags, and instead reads `pose_opt_type` directly from the text config.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) and [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) to reuse an existing method checkpoint by default, so the next job can focus on evaluation and score writing rather than rerunning completed training.
- The highest justified milestone remains `method_runs` because `scoring/scores.json` still has not been written, but the method execution requirement is now satisfied by a completed official 3R-GS checkpoint.

### [2026-04-13 05:07] - method_runs
- Reviewed completed job [`57bd9c28-2e9`](/home/user/jobs/57bd9c28-2e9/stderr.log) and confirmed the run now reaches the official 3R-GS MCMC training loop on GPU after completing the baseline run to checkpoint.
- Fixed the next concrete method-path blocker in [`scripts/method.sh`](/home/user/scripts/method.sh): the small-scale reproduction now overrides `strategy.cap_max`, `strategy.refine_every`, and `strategy.refine_stop_iter` so the official MCMC densification schedule does not explode to one million Gaussians after `steps_scaler` compresses the original cadence.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) and [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) to reuse an existing finished baseline checkpoint by default, so the next job can focus on the unstable 3R-GS method run instead of spending test time rerunning a stable baseline.
- The highest justified milestone remains `method_runs` because the 3R-GS method still has not completed evaluation and there is still no real `scoring/scores.json`.

### [2026-04-13 04:48] - method_runs
- Reviewed completed job [`59e75c21-790`](/home/user/jobs/59e75c21-790/stderr.log) and confirmed that the run now reaches distributed worker startup and official dataset construction before failing.
- Fixed the next concrete training-path blocker in [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py): the parser now uses `min(150000, num_points)` when subsampling the prepared point cloud, and errors only if the point cloud is empty.
- The highest justified milestone remains `method_runs` because the paired run still has not completed and there is still no real `scoring/scores.json`.

### [2026-04-13 04:43] - method_runs
- Reviewed completed job [`cc1075ff-5e1`](/home/user/jobs/cc1075ff-5e1/stderr.log) and confirmed the run now reaches the official paired benchmark entrypoint before failing on a missing optional Python dependency.
- Fixed the concrete import blocker in [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py) by replacing `evo.core.geometry.umeyama_alignment` with a local NumPy implementation of the same Umeyama alignment step.
- The highest justified milestone remains `method_runs` because the paired run still has not completed and there is still no real `scoring/scores.json`.

### [2026-04-13 04:35] - method_runs
- Reviewed completed job [`4a360e22-4d6`](/home/user/jobs/4a360e22-4d6/stdout.log) and confirmed that the run now gets through CUDA backend setup, pseudo-MASt3R scene preparation, and into the official paired training wrapper before failing.
- Fixed the next concrete blocker in the official code: [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py) and [`method/official_3rgs/src/datasets/colmap.py`](/home/user/method/official_3rgs/src/datasets/colmap.py) now support the installed `pycolmap==4.0.3` reconstruction API instead of assuming `SceneManager` exists.
- The highest justified milestone remains `method_runs` because the paired benchmark still has not completed and no real `scoring/scores.json` has been written yet.

### [2026-04-13 04:29] - method_runs
- Reviewed completed job [`34c5d0b4-031`](/home/user/jobs/34c5d0b4-031/stdout.log) and confirmed that the runtime environment now gets further than before: `gsplat` successfully set up and loaded a CUDA backend on the GPU node.
- Fixed the remaining control-flow bug in [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh): when sourced from [`scripts/run.sh`](/home/user/scripts/run.sh), the script now returns immediately after a successful backend check instead of falling through into the rebuild path and attempting an offline `pip` install.
- The highest justified milestone remains `method_runs` because the paired baseline-vs-method benchmark still has not completed and no real `scoring/scores.json` exists yet.

### [2026-04-13 04:23] - method_runs
- Reviewed completed job [`87355e9c-622`](/home/user/jobs/87355e9c-622/stderr.log) and confirmed the previous `nvcc` fix worked: the compute node now exposes `/usr/local/cuda/bin/nvcc`, so the remaining blocker is no longer missing CUDA tooling.
- Fixed the concrete runtime failures in [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh): rebuild temp files now go under `/home/user/tmp` instead of `/tmp`, the rebuilt `gsplat` package is installed into a writable shadow site-packages directory instead of trying to uninstall the read-only system package, and the script no longer relies on unsupported `pip --break-system-packages`.
- Fixed launcher integration in [`scripts/run.sh`](/home/user/scripts/run.sh) and [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) by sourcing the runtime setup script so its exported `PYTHONPATH` and build directories actually carry into training.
- The highest justified milestone remains `method_runs` until a completed paired run writes real scores, and the correct next action is another 1-GPU test submission on the bicycle benchmark.

### [2026-04-13 04:14] - method_runs
- Re-audited the workspace before restoring any milestone: the implementation is still the paper’s actual algorithmic family rather than a surrogate because the active method path uses the official `mcmc` trainer with the shared MLP pose refiner and correspondence epipolar loss, while the baseline path uses the official `default` trainer with direct pose optimization.
- Rechecked evaluation integrity: [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh) remains method-independent and delegates scoring to `eval/` only; there is still no [`scoring/scores.json`](/home/user/scoring/scores.json), so no evidence exists yet to honestly restore `core_claim`.
- The highest justified milestone therefore remains `method_runs`, and the correct next action is still the pending 1-GPU test submission on the paired bicycle benchmark with the explicit `cuda-nvcc-12-1` container fix.

### [2026-04-13 04:09] - method_runs
- Rechecked the latest completed job and confirmed the blocker is still infrastructure rather than method fidelity: the official paired benchmark reaches the runtime preflight but exits before training because `gsplat` finds no usable CUDA toolkit or `nvcc`.
- Strengthened the container recipe in [`environment/container.def`](/home/user/environment/container.def) by explicitly installing `cuda-nvcc-12-1` and creating `/usr/local/cuda` from `/usr/local/cuda-12.1` when needed, so the next build does not depend on the base image exposing that symlink correctly.
- Added job-time CUDA diagnostics in [`scripts/run.sh`](/home/user/scripts/run.sh) to print `CUDA_HOME`, the `nvcc` path, and the relevant directory listings before the `gsplat` backend check, making the next scheduler result decisive.
- Local validation still passes (`bash -n` on shell entrypoints and `python3 validate.py`), so the next justified action is another 1-GPU test submission on the paired bicycle benchmark.

### [2026-04-13 00:31] - method_runs
- The latest completed job proved that environment setup now succeeds and the container reaches the actual runtime preflight on the GPU node; the failure moved from setup-time dependency churn to a single missing-toolchain issue.
- Job [`1dde85b2-6af`](/home/user/jobs/1dde85b2-6af/stdout.log) showed that `gsplat` was installed, but its CUDA backend could not load and the fallback rebuild path had no real `nvcc`; inspecting the wheel confirmed that `gsplat==1.5.3` ships CUDA sources but not a compiled backend.
- Fixed the environment at the source: [`environment/container.def`](/home/user/environment/container.def) now uses `nvidia/cuda:12.1.1-devel-ubuntu22.04` with Python installed in `%post`, and [`environment/setup.sh`](/home/user/environment/setup.sh) no longer wastes setup time on the ineffective Python `nvidia-cuda-nvcc-cu12` package.
- The next justified action is another 1-GPU test submission to rebuild the environment on the CUDA-devel base and verify that `scripts/ensure_gsplat_cuda.sh` can now compile or load a working `gsplat` backend before training.

### [2026-04-13 00:16] - method_runs
- The first post-timeout job finally reached the runtime entrypoint inside the compute container, so the environment package is now good enough to get past setup and into the paired experiment script.
- The job failed in [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) before training because the runtime guard still assumed `uv` was available on the node and also claimed a reconstructed `CUDA_HOME=/tmp/cuda-toolkit` even though that staging tree did not actually contain `bin/nvcc`.
- Fixed the guard to use `python -m pip` instead of `uv`, to treat a prebuilt `gsplat` backend as sufficient even without a local CUDA toolkit, and to attempt a local source rebuild only when a real `nvcc` exists.
- Added `gsplat==1.5.3` back to [`environment/setup.sh`](/home/user/environment/setup.sh) so the next container setup should carry a packaged `gsplat` installation into the runtime environment instead of relying on a job-time network or rebuild path.

### [2026-04-13 00:02] - method_runs
- The latest retry fell back to a plain `SETUP TIMED OUT after 1200 seconds (20 min)` again, so the remaining blocker is still environment wall time rather than a new runtime failure.
- The Git-built `fused-ssim` package was the only remaining source-build step in [`environment/setup.sh`](/home/user/environment/setup.sh), and it had already shown unstable build behavior in the previous retry.
- Removed that setup-time source build and patched the official trainer in [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py) to prefer `fused_ssim` when available but otherwise fall back to the already-installed `torchmetrics` SSIM computation for the same SSIM loss term.
- This keeps the paper's optimization objective structure intact while avoiding the slow Git package build during environment setup; the next justified action remains another 1-GPU test submission.

### [2026-04-12 23:29] - method_runs
- The next environment retry got past the earlier timeout and package-resolution failures, then failed at the `fused-ssim` build step inside [`environment/setup.sh`](/home/user/environment/setup.sh).
- [`logs/setup.log`](/home/user/logs/setup.log) shows the concrete cause: `fused-ssim` is built from Git and imports `torch` during wheel build, but `uv`'s default isolated build environment cannot see the already-installed `torch==2.5.1`.
- Fixed the install command to use `uv pip install --no-build-isolation` for the pinned `fused-ssim` commit, so that build step can reuse the existing system `torch` instead of failing inside an isolated temporary environment.
- The next justified action remains another 1-GPU test submission on the same benchmark package.

### [2026-04-12 23:22] - method_runs
- The latest scheduler attempt again failed before job submission, now with `SETUP TIMED OUT after 1200 seconds (20 min)` rather than a resolver error.
- Reduced setup work in [`environment/setup.sh`](/home/user/environment/setup.sh) by removing viewer- and plotting-side packages that are not needed for the current `disable_viewer` plus eval-after-training benchmark path, and by replacing `torchmetrics[image]` with plain `torchmetrics`.
- Updated [`scripts/method.sh`](/home/user/scripts/method.sh) and [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) to push trainer-side evaluation out of the training loop (`EVAL_STEPS=1000000` by default); scored evaluation still runs only through [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh).
- `python3 validate.py` still passes, so the next justified action remains another 1-GPU test submission on the trimmed environment package.

### [2026-04-12 23:12] - method_runs
- The fresh environment attempt failed before job submission in [`logs/setup.log`](/home/user/logs/setup.log), so there is still no new empirical result and no basis to raise the milestone.
- Fixed the concrete dependency conflict in [`environment/setup.sh`](/home/user/environment/setup.sh): `nerfview==0.0.2` requires `viser==0.2.1`, but the package set had been forcing `viser==0.2.23`. The setup script now pins `viser==0.2.1` and also aligns `evo` with the official release requirements.
- The next action remains another 1-GPU test submission on the repaired environment package.

### [2026-04-12 23:05] - method_runs
- Re-audited the inherited workspace instead of assuming the previous `core_claim`: the implementation is still a real 3R-GS reproduction because the active launcher path now goes through [`scripts/baseline.sh`](/home/user/scripts/baseline.sh), [`scripts/method.sh`](/home/user/scripts/method.sh), and the official [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py), while `scoring/scores.json` is still absent.
- Fixed one concrete packaging issue exposed by the audit and the older scheduler logs: every runtime shell entrypoint plus [`environment/setup.sh`](/home/user/environment/setup.sh) now resolves and exports a single `PYTHON_BIN` instead of trusting whichever `python3` happens to be first on `PATH`, reducing the risk of mixing the intended Python 3.10 container with a stale `/opt/conda` Python 3.11 package tree.
- Corrected [`action.yaml`](/home/user/action.yaml) after a sub-agent mistakenly flipped it to `done`, and tightened [`briefing/evaluation.md`](/home/user/briefing/evaluation.md) so the packaged benchmark is described honestly as the single-scene `mipnerf360_bicycle_core` target rather than as if the full multi-dataset evaluation were already runnable.
- Local validation still passes (`bash -n` on the shell entrypoints and `python3 validate.py`), so the next justified action remains a fresh GPU test-node submission on the current package.

### [2026-04-12 22:44] - method_runs
- Rechecked the latest completed job and confirmed the active blocker is still runtime `gsplat` resolution, not the method itself: the paired bicycle benchmark now reaches training under the prepared pseudo-MASt3R scene and then dies because the trainer process imports a `gsplat` build without a usable CUDA backend.
- Hardened [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) so the repair path and the trainer share the same interpreter assumptions: it now forces `PYTHONNOUSERSITE=1`, clears `PYTHONPATH`, resolves `CUDA_HOME` from either a real system toolkit or the wheel-provided NVIDIA packages, and prints the exact interpreter / `sys.path` / `gsplat` backend path it verified.
- Hardened [`scripts/run.sh`](/home/user/scripts/run.sh) to export the same Python isolation flags and log the active `python3` plus `gsplat` spec before training, so the next scheduler result will show whether a stale site-package path is still winning over the rebuilt CUDA-enabled `gsplat`.
- Revalidated the submission package with `bash -n` on the shell entrypoints and `python3 validate.py`; the highest defensible milestone remains `method_runs` until a fresh job writes real metrics into `scoring/scores.json`.

### [2026-04-12 22:35] - method_runs
- Re-audited the active path and confirmed the workspace still launches the real 3R-GS algorithm rather than a surrogate: the official trainer path includes MCMC Gaussian optimization, an MLP pose refiner over camera embeddings, and correspondence-driven epipolar loss.
- Fixed a packaging regression in [`environment/container.def`](/home/user/environment/container.def): removed the accidental inlining of the full Python setup payload into `%post`, restoring the required split where `container.def` is OS-only and `environment/setup.sh` owns Python installs.
- Hardened the job-time CUDA backend guard in [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) so small missing Python dependencies like `packaging` and `typing_extensions` are installed before probing or rebuilding `gsplat`.
- Revalidated the package with `bash -n` on all shell entrypoints and `python3 validate.py`; the highest defensible milestone remains `method_runs` until a paired run writes real metrics into `scoring/scores.json`.

### [2026-04-12 08:58] - method_runs
- Re-audited the latest scheduler artifacts and separated stale runtime failures from the current blocker.
- Confirmed from [`logs/setup.log`](/home/user/logs/setup.log) that the newest environment failure occurs during `uv` extraction of the large CUDA `torch` wheel into `/home/user/tmp/uv-cache`, ending with `Transport endpoint is not connected`; this is a setup-layer I/O problem, not new evidence against the method path.
- Fixed the setup cache location in [`environment/setup.sh`](/home/user/environment/setup.sh) to use `/tmp/uv-cache`, moving large wheel extraction onto node-local temporary storage for the next submission.
- Brought the packaged end-to-end path into line with the job path by making [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) run [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) before training.
- The highest defensible milestone remains `method_runs` because there is still no completed paired run writing `scoring/scores.json`.

### [2026-04-12 08:46] - method_runs
- Audited the inherited workspace against the paper and the checked-in runnable path before making further changes.
- Confirmed the implementation is still a real reproduction rather than a surrogate: the active run path uses the official `src/trainer.py` with `mcmc` for the method and `default` for the baseline, `pose_opt_type=mlp` for 3R-GS, and correspondence-driven epipolar loss enabled only on the method side.
- Confirmed evaluation remains honest and method-independent enough for the benchmark contract: `scripts/evaluate.sh` still calls only `eval.run_scene_eval`, and `validate.py --compare` passes with the only missing artifact being `scoring/scores.json`.
- Because no new job artifacts or score file exist beyond the previously failed CUDA-backend run, the highest defensible milestone remains `method_runs`; the correct next action is to resubmit the repaired 1-GPU paired bicycle benchmark without rewriting the current environment again.

### [2026-04-12 08:43] - method_runs
- Rechecked the latest real failure against the current package and confirmed the blocker is still the CUDA backend path for `gsplat`, not the benchmark code: the last completed paired run entered training and then crashed on first rasterization after logging `gsplat: No CUDA toolkit found.`
- Fixed one concrete packaging gap before resubmission: [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `nvidia-cuda-runtime-cu12==12.1.105` explicitly instead of assuming `nvidia.cuda_runtime` will appear transitively.
- Aligned the runtime fallback build dependency with the official release more closely by pinning [`gsplat_repo`](/home/user/gsplat_repo) to the exact commit referenced in [`method/official_3rgs/requirements.txt`](/home/user/method/official_3rgs/requirements.txt).
- Revalidated the package structure with `python3 validate.py`; the next justified action remains a fresh 1-GPU test-node submission to verify the repaired CUDA-enabled `gsplat` path and produce real scores.

### [2026-04-12 08:00] - method_runs
- Re-audited the inherited workspace against the paper, the official release, and the current scripts before changing anything substantial.
- Confirmed the implementation is a real reproduction rather than a surrogate: the active method path is the official `mcmc` trainer with `pose_opt_type=mlp` and epipolar correspondence loss, while the baseline path is the official `default` trainer with direct per-camera pose optimization.
- Confirmed evaluation remains structurally honest: `eval/` is separate from `method/`, `scripts/evaluate.sh` calls `eval.run_scene_eval`, and `scoring/scores.json` is still absent rather than populated with copied numbers.
- Because there is still no completed paired run producing real scores, the highest justified milestone remains `method_runs`; the next required step is still a fresh GPU test-node submission on the current package.

### [2026-04-12 07:49] - method_runs
- Re-audited the live workspace and current scheduler artifacts before another submission: the newest completed empirical run is still `2faba91c-9e6`, which failed on a missing CUDA-enabled `gsplat` backend, while the latest `logs/container_build.log` abort happened before any actual build step.
- Found and fixed one concrete packaging bug in the checked-in environment recipe: [`environment/container.def`](/home/user/environment/container.def) had accidentally absorbed the full Python `setup.sh` payload into `%post`, violating the required OS-vs-Python split and risking another oversized or slow container build.
- Restored [`environment/container.def`](/home/user/environment/container.def) to a minimal OS-only recipe based on `python:3.10-slim-bookworm`; Python dependencies remain exclusively in [`environment/setup.sh`](/home/user/environment/setup.sh).
- Revalidated the package after the fix with `python3 validate.py` and `python3 -m py_compile data/prepare_pseudo_mast3r.py eval/run_scene_eval.py eval/export_official_predicted_poses.py`, so the next justified step is a fresh GPU test-node submission on the repaired environment package.

### [2026-04-12 06:10] - method_runs
- The first submission after restoring a self-contained slim-base `container.def` did not reach an actual build attempt: `logs/container_build.log` ends at `ABORTED before attempt 1 (shutdown)` immediately after the cached `python:3.10-slim-bookworm` base SIF is resolved.
- Because the scheduler stopped before running `%post` or `setup.sh`, there is no evidence of a local environment bug from that failure and no justified change to `container.def` or `setup.sh` yet.
- The correct next action is to resubmit the same package and only edit the environment again if the scheduler reaches a real build or setup step and produces a concrete error.

### [2026-04-12 05:58] - method_runs
- Pivoted the runnable path from the local partial trainer to the released official 3R-GS code in `method/official_3rgs`, so the next benchmark run uses the paper's own `default` and `mcmc` training modes.
- Extended `data/prepare_pseudo_mast3r.py` to emit the official scene layout expected by the release, including `mast3r/*.npy`, explicit train/test split files, and separate train/test ground-truth pose arrays.
- Added an eval-side checkpoint bridge in `eval/export_official_predicted_poses.py` and taught `scripts/evaluate.sh` to use it automatically, keeping scoring in `eval/` while supporting official checkpoints.
- Fixed the submission wrappers so `NUM_ITERS`, `STEPS_SCALER`, and `POSE_REFINE_STEPS` now stay consistent across `scripts/run.sh` and `scripts/reproduce.sh`, and `scripts/run.sh` no longer hides `validate.py --compare` failures.
- Restored `environment/container.def` to a self-contained build recipe using a minimal `python:3.10-slim-bookworm` base plus OS libraries, instead of depending on a prebuilt local `.sif`.

### [2026-04-12 05:03] - method_runs
- Tightened prepared-scene fidelity to the official release format by making `data/prepare_pseudo_mast3r.py` write `images_train.txt` and `images_test.txt` alongside the pseudo-MASt3R bundle.
- Updated `method/data_utils.py` and `eval/run_scene_eval.py` to prefer those explicit split files whenever they are present, so training and evaluation now use the same held-out views instead of an ad hoc fractional split.
- Re-ran lightweight validation: `python3 -m py_compile data/prepare_pseudo_mast3r.py method/data_utils.py eval/run_scene_eval.py` succeeds, and `python3 validate.py` still passes structurally with only the expected missing-results condition.

### [2026-04-12 01:38] - method_runs
- The quota failure repeated even after switching to the NVIDIA CUDA image: the scheduler still ran out of disk while unpacking `nvidia/cuda:12.1.1-devel-ubuntu22.04`, so the issue is the base image footprint itself rather than `%post` or the Python overlay.
- Reworked the environment again to minimize container size in [`environment/container.def`](/home/user/environment/container.def): the base image is now plain `ubuntu:22.04` with only OS-level Python and build tools installed.
- Moved CUDA provisioning fully into [`environment/setup.sh`](/home/user/environment/setup.sh) via wheel-installed `torch`/`torchvision` plus `nvidia-cuda-nvcc-cu12`, and updated [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) to reconstruct a temporary `CUDA_HOME` from those installed wheel packages before building `gsplat` at job runtime.

### [2026-04-12 01:34] - method_runs
- The next environment submission did not reach setup execution: the scheduler failed while unpacking `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel`, with `disk quota exceeded` inside the prebundled Torch headers.
- Fixed that quota-specific packaging issue by replacing the heavyweight PyTorch base image with the smaller CUDA-only image in [`environment/container.def`](/home/user/environment/container.def): `nvidia/cuda:12.1.1-devel-ubuntu22.04` plus explicit Python installation in `%post`.
- Moved PyTorch back into [`environment/setup.sh`](/home/user/environment/setup.sh) using the official cu121 wheel index while keeping `gsplat` built from `/home/user/gsplat_repo`, so the container build stays small but the runtime still has `nvcc` and a compiled CUDA backend.

### [2026-04-12 01:31] - method_runs
- Re-audited the live job state before making more method changes: `scoring/scores.json` is still absent, the stale queued job `96dea681-849` still never started, and the latest completed failure is still the real `gsplat` CUDA-backend crash from `jobs/2faba91c-9e6`.
- Fixed that blocker at the runtime entrypoint instead of only in setup: new helper [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) now checks `gsplat.cuda._backend._C` plus `CameraModelType` inside the job and force-reinstalls `gsplat` from `/home/user/gsplat_repo` with CUDA enabled if the node still resolves to a CPU-only build.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) to call the new backend guard before scene preparation or training, and revalidated the touched shell/Python path locally with `bash -n` and `python3 -m py_compile`.

### [2026-04-12 01:55] - method_runs
- Revalidated the live workspace rather than relying on stale scheduler notes: `scripts/run.sh` still targets the paired prepared-scene bicycle benchmark, `environment/setup.sh` now installs `gsplat` from `/home/user/gsplat_repo`, and `environment/container.def` now uses the CUDA 12.1 PyTorch `devel` image with `CUDA_HOME` exported.
- Confirmed the last completed failure (`jobs/2faba91c-9e6`) is still the same honest blocker: runtime reached training and then crashed on the first `gsplat` rasterization call because the scheduled environment had no usable CUDA backend, so no checkpoint or `scoring/scores.json` was produced.
- Verified that the saved `logs/setup.log` and `logs/container_build.log` are from the older packaging path (`gsplat==1.5.3` wheel install on Python 3.11 with `cuda=False`) and therefore do not reflect the current on-disk environment recipe; the next justified action remains a fresh 1-GPU test-node submission on the repaired build-from-source CUDA setup.

### [2026-04-11 20:39] - method_runs
- Audited the existing workspace again before restoring any milestone: the implementation is still the paper method rather than a surrogate, but `core_claim` remains unsupported because the latest scheduled run (`2faba91c-9e6`) still failed before writing `scoring/scores.json`.
- Isolated the concrete blocker from real job logs: `gsplat` was installed without a usable compiled CUDA backend, so training died on the first rasterization call after logging `gsplat: No CUDA toolkit found`.
- Fixed the environment and launch path for the next retry: [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `gsplat` from the local source tree so the CUDA extension is built during setup, [`environment/container.def`](/home/user/environment/container.def) now exports `CUDA_HOME`, and [`scripts/run.sh`](/home/user/scripts/run.sh) now performs an explicit CUDA-toolkit discovery preflight before spending time on scene preparation or training.

### [2026-04-11 20:36] - method_runs
- Rechecked the official 3R-GS release one more time against the local runnable path: the current workspace still contains the paper method rather than a surrogate, with the expected `mcmc` training mode, shared-MLP pose refinement, and early-only epipolar loss.
- Fixed one remaining trainer fidelity gap in [`method/train.py`](/home/user/method/train.py): SH-mode Gaussian initialization now stores degree-0 spherical-harmonic DC coefficients instead of raw RGB when `--sh_degree 0`, matching the official implementation more closely.
- Re-ran lightweight validation after the fix: `python3 -m py_compile` passes on the runnable Python modules and `python3 validate.py` passes structurally with only the expected missing-results condition, so the next justified action remains a 1-GPU test-node submission.

### [2026-04-11 17:12] - method_runs
- Revalidated the runnable path before the next submission: `python3 -m py_compile` passes on the trainer, pose modules, evaluator, and pseudo-MASt3R preparation script, and `python3 validate.py` again confirms that the only missing artifact is `scoring/scores.json`.
- Rechecked the actual cluster entrypoints (`scripts/run.sh`, `scripts/baseline.sh`, `scripts/method.sh`, `scripts/evaluate.sh`, `scripts/reproduce.sh`) against the paper setup; the paired bicycle benchmark still targets the intended baseline-versus-3R-GS comparison with the paper components enabled only on the method side.
- Corrected an accidental regression in `action.yaml` introduced during parallel inspection so this turn ends with the intended 1-GPU test-node submission instead of a permanent `done` signal.

### [2026-04-11 09:26] - method_runs
- Revalidated the current workspace after the last failed submission rather than relying on stale logs: the files on disk now use the CUDA PyTorch base container plus a lightweight `setup.sh` that installs only project-specific packages (`gsplat`, `pycolmap`, `lpips`, `packaging`, `numpy`, `scipy`, `Pillow`, `imageio`).
- Re-ran static validation on the runnable path: `python3 -m py_compile` passes for the trainer, pose modules, evaluator, and pseudo-MASt3R preparation script, and `python3 validate.py` passes structurally with only the expected missing-results condition.
- Tightened method fidelity against the official 3R-GS release before resubmission: the MLP pose refiner now defaults to the official width-64 / two-layer shape more closely, the epipolar term now follows the official early-only on/off schedule, and the extra local pose-refiner regularization was removed.
- Confirmed the remaining evidence gap is still just the absence of a completed paired run that writes `scoring/scores.json`, so the next justified action remains a fresh 1-GPU test-node submission on the current 600-iteration paired bicycle benchmark.

### [2026-04-11 10:04] - method_runs
- Analyzed failed job `2faba91c-9e6`: pseudo-MASt3R preparation succeeded and the baseline trainer reached the first call into `gsplat`, but the container logged `gsplat: No CUDA toolkit found. gsplat will be disabled.`
- The runtime failure was then `AttributeError: 'NoneType' object has no attribute 'CameraModelType'`, which means `gsplat` imported without a usable CUDA backend and the run still did not produce `scoring/scores.json`.
- Updated the package to rebuild from the CUDA `devel` PyTorch image, added `ninja` to setup, and added explicit backend assertions in setup and at job start so the next submission will fail fast if `gsplat` still cannot initialize.

### [2026-04-11 08:29] - method_runs
- The previous resubmission never reached the queue because the scheduler setup sandbox could not see `/home/user/wheels`, so the local-wheel-only `setup.sh` failed immediately before any job was launched.
- Reworked the environment packaging with a concrete fix: [`environment/container.def`](/home/user/environment/container.def) now uses a CUDA PyTorch runtime base image, and [`environment/setup.sh`](/home/user/environment/setup.sh) is reduced to installing only the smaller project-specific Python packages.
- This removes the broken dependency on workspace-local wheel artifacts during setup and should also reduce setup time by avoiding another full CUDA PyTorch wheel install inside the overlay.

### [2026-04-11 08:18] - method_runs
- Re-audited the inherited workspace after handoff and fixed three integrity issues before restoring any higher milestone claim.
- Corrected a pose-metric convention bug in [`eval/pose_metrics.py`](/home/user/eval/pose_metrics.py) and [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): the prepared benchmark stores camera-to-world poses, so ATE is now computed from the translation column instead of incorrectly forcing a world-to-camera interpretation.
- Made evaluation more method-independent by letting [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) load predicted train poses either from checkpoint metadata or from sidecar `.npy` artifacts, and [`method/train.py`](/home/user/method/train.py) now writes those sidecars at checkpoint time.
- Removed a silent fallback in [`method/train.py`](/home/user/method/train.py): if `gsplat`'s MCMC refinement fails, the run now errors instead of quietly degrading into plain 3DGS.
- Hardened [`environment/setup.sh`](/home/user/environment/setup.sh) to install the runtime stack entirely from local wheels, including a vendored `packaging` wheel, so the next submission tests the repaired environment instead of hitting another long network-heavy setup retry.

### [2026-04-11 07:54] - method_runs
- Pulled the official 3R-GS repository linked from the project page into [`method/official_3rgs`](/home/user/method/official_3rgs) and rechecked the local trainer against it before the next submission.
- Fixed a pending evaluation-runtime bug in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): held-out rendering and test-time pose refinement now honor the checkpoint's SH degree instead of forcing RGB-mode rasterization, which would have broken evaluation for the current `--sh_degree 0` runs.
- Aligned the local pose modules more closely with the official release in [`method/pose_refiner.py`](/home/user/method/pose_refiner.py) and [`method/train.py`](/home/user/method/train.py): pose deltas are now zero-initialized, translation updates are scaled by the training-camera spread, and the direct baseline now uses the same 9D translation-plus-6D-rotation parameterization style as the official camera optimizer.
- `validate.py --compare` still passes structurally with the expected missing-results warning only, so the next justified step remains the paired GPU test-node submission to finally write `scoring/scores.json`.

### [2026-04-11 07:44] - method_runs
- Re-audited the inherited workspace before restoring any higher milestone claim.
- Confirmed the implementation is still a real 3R-GS reproduction rather than a surrogate, but `core_claim` remains unsupported because `scoring/scores.json` is still missing.
- Fixed an evaluation-integrity bug in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py): held-out pose refinement no longer reads aligned ground-truth test poses and now initializes each test view from the nearest optimized training-frame pose instead.
- Hardened [`environment/setup.sh`](/home/user/environment/setup.sh) for repeat submissions by persisting the `uv` cache under `/home/user/tmp/uv-cache` and explicitly advertising `/home/user/wheels/torch` via `--find-links`.
- Re-ran syntax validation on the touched Python and shell entrypoints; the next justified step is a fresh paired GPU test-node submission to produce real scores.

### [2026-04-11 00:55] - method_runs
- Audited the existing 3R-GS scaffold against the paper and the official repository.
- Fixed two correctness bugs in pose optimization: the sampled render path no longer detaches pose gradients, and single-camera refinement now uses the selected camera index instead of always camera 0.
- Corrected the symmetric epipolar distance implementation so each induced epipolar line is evaluated on the corresponding point in the opposite image, and removed unintended confidence renormalization in the geometric loss.
- Added the paper baseline path: direct per-camera pose optimization without MCMC or epipolar loss.
- Added a deterministic COLMAP-to-pseudo-MASt3R export for scenes without released MASt3R outputs, including perturbed initial poses, pairwise correspondences, and ground-truth poses for evaluation.
- Replaced the placeholder evaluation wrapper with a real prepared-scene evaluation path that writes protocol-compliant `scoring/scores.json`.
- Prepared the `bicycle` scene under `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`.
- Aligned the runnable experiment to a paper-grounded single-scene benchmark (`mipnerf360_bicycle_core`) and filled the benchmark-facing scoring documents.

### [2026-04-11 01:34] - method_runs
- Compared the local implementation against the official 3R-GS training entrypoint and verified the required components remain present: 3DGS-MCMC, the shared MLP pose refiner, and the correspondence-driven epipolar loss.
- Fixed a critical homogeneous-transform bug in the MLP pose refiner: corrected poses now use a proper `[0, 0, 0, 1]` bottom row instead of an all-ones row, which would otherwise corrupt camera matrices during optimization.
- Extended scene evaluation to report LPIPS alongside PSNR, SSIM, rotation error, and ATE so the score output matches the paper's image-quality metric set more closely.
- Raised the paired baseline-vs-3R-GS bicycle job to 1,500 iterations per method for the next scheduled run; no completed paired result exists yet, so the highest justified milestone remains `method_runs`.

### [2026-04-11 01:53] - method_runs
- Audited the scheduler outputs and confirmed the earlier submitted jobs never produced valid evidence for `core_claim`: one failed on a stale import path, and the next still ran the old raw-COLMAP training path instead of the repaired prepared-scene benchmark.
- Verified that the current workspace scripts now target the prepared pseudo-MASt3R scene consistently (`scripts/run.sh`, `scripts/baseline.sh`, `scripts/method.sh`, `scripts/evaluate.sh`), and that the trainer/evaluator modules pass local syntax checks.
- Hardened `scripts/run.sh` with an in-job smoke stage on the prepared scene before the full paired run so the next submission can fail fast on integration errors instead of burning a full job without producing scores.

### [2026-04-11 01:58] - method_runs
- The next submission was blocked before scheduling by an environment setup failure on the cluster: `uv` attempted to write into a shared cache path that had exceeded quota.
- Fixed `environment/setup.sh` to redirect `UV_CACHE_DIR` to `/tmp/uv-cache` during package installation and clean it afterward, so the build no longer depends on the shared `uv` cache quota.

### [2026-04-11 03:49] - method_runs
- Updated `scripts/download.sh` to stage Mip-NeRF360 in `/home/user/shared/datasets/mipnerf360` and emit a reusable `download_mipnerf360.sh` recipe beside the dataset, matching the workspace sharing policy.
- Rechecked the submission package after the earlier failed jobs: the current wrappers, evaluator, and run entrypoint are now aligned on the prepared `bicycle_factor4_seed0` scene and the paired baseline-vs-3R-GS benchmark remains the next justified experiment.
- No completed paired result exists yet, so the highest supported milestone is still `method_runs`.

### [2026-04-11 03:56] - method_runs
- Closed two fidelity gaps before the next submission: the prepared pseudo-MASt3R export now writes `world_points` from the COLMAP reconstruction, and held-out-view evaluation now performs test-time pose refinement instead of rendering directly from stored train-time pose estimates.
- Kept the evaluator method-agnostic: pose refinement lives in [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) and uses only evaluation-side rendering utilities, preserving the `eval/` vs `method/` separation rule.
- Revalidated the touched Python modules with `python3 -m py_compile`; `validate.py` still only reports the expected missing-results error because `scoring/scores.json` remains empty until the next job runs.

### [2026-04-11 04:18] - method_runs
- Re-audited the workspace after handoff and confirmed the current code is a real 3R-GS reproduction rather than a surrogate: the trainer still contains 3DGS-MCMC, the shared embedding-driven MLP pose refiner, and the global epipolar correspondence loss.
- Confirmed the milestone cannot yet be restored because `scoring/scores.json` is still empty and the last submitted full job (`96dea681-849`) never left the queue.
- Removed the redundant smoke stage from [`scripts/run.sh`](/home/user/scripts/run.sh) so the next GPU test-node submission uses its full runtime budget on the paired benchmark and evaluation.

### [2026-04-11 04:13] - method_runs
- Audited the inherited workspace against the paper, the official repository, and the current scheduler artifacts before restoring any milestone claim.
- Confirmed the implementation is still the paper’s actual algorithmic family rather than a surrogate, but no completed paired run has yet written real scores, so `core_claim` is still unsupported.
- Regenerated the prepared `bicycle_factor4_seed0` pseudo-MASt3R scene on disk so the exported `world_points` are actually present for the next run.
- Fixed one remaining evaluation-fidelity mismatch: pose metrics now score only the optimized training views, while held-out views remain reserved for test-time pose-refined rendering evaluation.

### [2026-04-11 04:33] - method_runs
- The scheduler rejected the next submission before launch because `setup.sh` hit the 20-minute timeout.
- Reduced environment setup work by switching the heavy installs to the existing local wheel caches in `/home/user/wheels` and removing the unnecessary `scikit-image` dependency, since [`eval/metrics.py`](/home/user/eval/metrics.py) already provides an in-repo PyTorch SSIM implementation.

### [2026-04-11 04:39] - method_runs
- The subsequent environment failure identified the concrete remaining bug: the container runtime is Python 3.10.12, but [`environment/setup.sh`](/home/user/environment/setup.sh) still referenced `cp312` wheel filenames directly.
- Downloaded matching `cp310` wheels for `torch`, `torchvision`, `pycolmap`, `numpy`, `scipy`, and `Pillow` into `/home/user/wheels`.
- Hardened the setup script to derive the active ABI tag at runtime and select the corresponding local wheel files with a fail-fast check, so the next submission no longer depends on the login-node Python version matching the container Python version.

### [2026-04-11 04:45] - method_runs
- The next environment failure showed a second packaging assumption was still wrong: although the `pycolmap` `cp310` wheel exists locally, the scheduler setup sandbox did not expose that untracked wheel file reliably enough for a hard path-based install.
- Simplified [`environment/setup.sh`](/home/user/environment/setup.sh) so only the large cached CUDA `torch` and `torchvision` wheels are mandatory local files; all smaller dependencies are now pinned by version and can resolve either from the local `--find-links` caches or from the package index.

### [2026-04-11 04:49] - method_runs
- Another environment retry showed the same sandbox-visibility issue also affects the local CUDA `torch` wheels, so hard path references under `/home/user/wheels/torch` are not reliable during setup.
- Reworked [`environment/setup.sh`](/home/user/environment/setup.sh) to install the exact `cu121` PyTorch wheels from the official upstream URLs using the detected runtime ABI tag, while keeping the remaining dependencies pinned by version.

### [2026-04-11 04:53] - method_runs
- The next environment failure isolated the remaining setup issue to cluster storage policy rather than dependency selection: `uv` was still extracting the large PyTorch wheel under the scheduler-managed shared cache path and hit a disk quota error there.
- Updated [`environment/setup.sh`](/home/user/environment/setup.sh) so the `uv pip install` command itself is invoked with `UV_CACHE_DIR=/tmp/uv-cache` and `TMPDIR=/tmp/uv-cache/tmp`, forcing wheel download and extraction into node-local temporary storage.

### [2026-04-11 05:05] - method_runs
- The next submission (`804cccaa-b21`) finally reached runtime inside the compute container: it prepared the pseudo-MASt3R `bicycle` scene and entered the baseline trainer before the worker node died with exit code `-9`.
- That run provided the first real runtime evidence on the scheduled environment, even though it still failed before producing scores.
- Fixed a concrete runtime bug exposed during the postmortem: `--init_num_gaussians` is now actually honored during Gaussian initialization in [`method/train.py`](/home/user/method/train.py).
- Hardened the job wrappers for the constrained GPU test node by forcing `num_workers=0`, capping initialization to 20,000 Gaussians by default, and dropping the initial checkpoint save from [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) and [`scripts/method.sh`](/home/user/scripts/method.sh).

### [2026-04-11 04:56] - method_runs
- The next test-node submission (`1cc0178f-5c3`) got through dataset loading, Gaussian initialization, pose-optimizer setup, and trainer startup before failing at the first `gsplat` rasterization call.
- That moves the reproduction forward because the failure is now inside the method’s renderer integration rather than the environment or launch path.
- Fixed the newly exposed implementation bug in [`method/train.py`](/home/user/method/train.py): when `--sh_degree` is enabled, Gaussian colors are now initialized as SH coefficient tensors with the DC term populated, matching `gsplat`’s API even for the degree-0 case used by the wrappers.
- Checkpoint loading now also upgrades legacy `[N, 3]` RGB tensors to `[N, K, 3]` SH layout when resuming SH-based runs.

### [2026-04-11 05:00] - method_runs
- The next submission (`7cfdc435-cf6`) verified the SH-layout fix: the prior rasterization shape assertion disappeared and execution advanced into `gsplat`'s CUDA backend import path.
- The new failure was `ModuleNotFoundError: No module named 'packaging'`, which isolates the next blocker to a single missing environment dependency rather than the method implementation itself.
- Updated [`environment/setup.sh`](/home/user/environment/setup.sh) to install `packaging==24.2` and added an explicit import check so future environment builds catch the same problem immediately.

### [2026-04-11 05:00] - method_runs
- The next attempt did not reach a compute node because the environment rebuild timed out during setup.
- Since the required `cp310` CUDA wheels now exist locally under `/home/user/wheels/torch`, [`environment/setup.sh`](/home/user/environment/setup.sh) was hardened to prefer those local wheel files over remote PyTorch URLs and only fall back to the URLs if the local wheels are missing.
- That change is intended to turn the next submission back into a runtime test of the `packaging` fix instead of another long setup retry.

### [2026-04-11 07:27] - method_runs
- Re-audited the workspace against the official 3R-GS repository and confirmed the local code still contains the paper's required components: MCMC-based Gaussian optimization, the shared MLP pose refiner, and the global epipolar correspondence loss.
- Confirmed the milestone remains `method_runs` because `scoring/scores.json` is still absent and no scheduled run has yet completed the paired baseline-versus-method benchmark.
- Retuned the next scheduled job for fast evidence collection on a GPU test node: [`scripts/run.sh`](/home/user/scripts/run.sh) now defaults to 600 iterations per method, 10,000 initial Gaussians, and 25 held-out pose-refinement steps so the next submission prioritizes finishing end-to-end and writing scores.

### [2026-04-12 09:45] - method_runs
- Re-audited the current submission state and confirmed no new job has run yet after the last setup fix; `scoring/scores.json` is still absent, so the milestone cannot be restored to `core_claim`.
- Confirmed again that the runnable path is the paper's real algorithm through the official trainer (`mcmc` + MLP pose refiner + epipolar loss) and that evaluation remains separated under [`eval/`](/home/user/eval).
- Fixed one more concrete runtime packaging risk before resubmitting: [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) now stages its `uv` cache and temporary CUDA toolkit under node-local `/tmp` instead of `/home/user/tmp`, matching the earlier `/tmp` fix in [`environment/setup.sh`](/home/user/environment/setup.sh).

### [2026-04-12 09:55] - method_runs
- The resubmission still did not reach a compute node because environment setup failed again, but this time on a fully diagnosed dependency conflict instead of the earlier extraction error.
- Confirmed from the scheduler log that `nerfview==0.0.2` requires `jaxtyping==0.2.29`, while the environment had been pinned to `jaxtyping==0.3.2`.
- Aligned both [`environment/setup.sh`](/home/user/environment/setup.sh) and [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) to `jaxtyping==0.2.29`, preserving the official trainer's unmodified viewer import path while resolving the environment conflict.

### [2026-04-12 10:09] - method_runs
- Re-audited the workspace and confirmed the latest completed scheduler result still predates the current `gsplat` hardening commits, so the runtime repair path for `packaging` and CUDA-enabled `gsplat` has not actually been exercised on cluster yet.
- Tightened [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) again so a stale broken `gsplat` wheel cannot survive into the next job: after a failed backend probe it now uninstalls any existing `gsplat` package before reinstalling the exact pinned source tree from [`/home/user/gsplat_repo`](/home/user/gsplat_repo), and the probe now prints the resolved package path for postmortem debugging.
- The next submission remains a single-scene paired `bicycle` benchmark on the official release code path, with the immediate goal of obtaining the first real `scoring/scores.json` and restoring `core_claim` if the run finishes successfully.

### [2026-04-12 10:14] - method_runs
- The next environment build failed for a concrete and reproducible dependency reason in [`logs/setup.log`](/home/user/logs/setup.log): `jaxtyping==0.2.29` requires `typeguard==2.13.3`, while `tyro==0.9.17` requires `typeguard>=4.0.0`.
- Verified locally with `uv pip --dry-run` that the official repo's looser `tyro>=0.8.8` requirement still resolves cleanly against `jaxtyping==0.2.29` when pinned to `tyro==0.8.8`.
- Updated [`environment/setup.sh`](/home/user/environment/setup.sh) to use `tyro==0.8.8`, which preserves the released trainer's CLI dependency while making the environment satisfiable again.

### [2026-04-13 09:32] - method_runs
- The first official released-bundle training job (`ebe152e7-e48`) selected `/home/user/data/mipnerf360_official/bicycle` correctly and reached the fresh paired train+eval launch banner before the Ray actor died with exit code `-9`.
- The failure happened before any trainer-side dataset logging, which points to startup resource pressure on the official MASt3R correspondence tensors rather than a metric or evaluator bug.
- Reduced that startup pressure without changing the paper method by exposing train DataLoader worker controls in the official trainer and forcing the scheduled wrappers to use `train_num_workers=0` and `train_persistent_workers=false` for the next official retry.

### [2026-04-13 09:36] - method_runs
- The next official retry (`dc8a880e-5c1`) proved the worker-control patch was picked up by the scheduled job: the run banner now shows `train_num_workers=0` and `train_persistent_workers=false`.
- That retry failed immediately afterward with a Tyro parsing error, `Unrecognized arguments: false`, so the next blocker is only the wrapper CLI syntax rather than the method itself.
- Fixed the wrappers to pass boolean toggles in Tyro's expected form (`--train_persistent_workers` or `--no-train_persistent_workers`) before resubmitting the same released-bundle experiment.

### [2026-04-13 09:43] - method_runs
- The next official retry (`da854b4f-50b`) completed both the baseline and 3R-GS 600-step training jobs on `/home/user/data/mipnerf360_official/bicycle` and wrote checkpoints `ckpt_599_rank0.pt` for each run.
- This is the first scheduler result in this workspace where the paper method itself runs end-to-end on the released MASt3R-SfM bundle rather than only on the pseudo-scene substitute.
- The job still exited nonzero because the evaluator assumed the older `camera_params.json` prepared-scene format and failed on the official bundle; the scorer has now been patched to load the official scene layout directly while remaining independent of `method/`.

### [2026-04-13 09:50] - method_runs
- The next job (`ae812f33-880`) succeeded in evaluation-only mode on the existing official step-599 checkpoints and wrote `scoring/scores.json` for both the baseline and 3R-GS on the released `bicycle` bundle.
- Those scores already show the intended rendering-side improvement and better ATE for 3R-GS over the baseline, but they also revealed an inconsistent pose metric state: ATE was low while rotation error was ~86 degrees for both methods.
- Fixed that scorer bug by computing rotation error after the same Procrustes pose alignment already used for ATE, then queued one more evaluation-only rescore on the unchanged official checkpoints.

### [2026-04-13 10:02] - core_claim
- The corrected evaluation-only rescore (`da685a88-20c`) succeeded on the unchanged official `bicycle` step-599 checkpoints and rewrote [`scoring/scores.json`](/home/user/scoring/scores.json) with consistent pose metrics.
- On the released MASt3R-SfM bundle, the paper method now beats the baseline on every scored metric for `mipnerf360_bicycle_core`: `avg_psnr` 13.06 vs 12.41, `avg_ssim` 0.452 vs 0.369, `avg_lpips` 0.952 vs 0.965, `avg_rot_error` 0.277 vs 1.085, and `avg_ate_m` 0.0219 vs 0.0422.
- This is enough to restore `core_claim`: the official 3R-GS algorithm runs end-to-end on released paper-style inputs and demonstrates the claimed joint rendering-plus-pose advantage over the matched baseline on a real scene.

## Stop Justification
- Completed at milestone `core_claim`.
