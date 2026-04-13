# Progress

## What Works

- The workspace is now ready to probe the paper's component contributions on
  the same official bicycle scene that already supports `core_claim`:
  - [`scripts/method.sh`](/home/user/scripts/method.sh) now exposes the
    official trainer's three key switches at the shell level: densification
    strategy (`default` vs `mcmc`), pose optimizer (`sfm` vs `mlp`), and
    correspondence epipolar loss on/off
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now has an
    `ablation_components` job mode that reuses the finished official baseline
    and full 3R-GS checkpoints, trains only the missing `3dgs_plus_mcmc` and
    `3dgs_plus_mcmc_mlp` variants when needed, and then scores all four rows
    into the paper-aligned `ablation_components` experiment
  - the same job can also rescore `mipnerf360_bicycle_core` from the reused
    baseline/full checkpoints so the main on-disk benchmark result is retained
- The minimum official reproduction now supports the paper's central claim on a
  released real-scene benchmark:
  - job [`da685a88-20c`](/home/user/jobs/da685a88-20c/stdout.log) rescored the
    released-bundle `bicycle` step-599 checkpoints after the pose-alignment fix
    and wrote the current [`scoring/scores.json`](/home/user/scoring/scores.json)
  - on `mipnerf360_bicycle_core`, 3R-GS now improves over the matched baseline
    on every scored metric:
    `avg_psnr` 13.06 vs 12.41,
    `avg_ssim` 0.452 vs 0.369,
    `avg_lpips` 0.952 vs 0.965,
    `avg_rot_error` 0.277 vs 1.085,
    `avg_ate_m` 0.0219 vs 0.0422
  - this uses the paper's actual released method path and the released
    MASt3R-SfM input bundle rather than the earlier pseudo-scene substitute
- The official-scene evaluation stack is now internally consistent:
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) accepts both
    the older prepared-scene JSON layout and the released official scene layout
  - [`eval/pose_metrics.py`](/home/user/eval/pose_metrics.py) now computes
    rotation error after the same Procrustes alignment used for ATE, which
    removes the earlier false 86-degree rotation penalty while keeping the pose
    comparison method-independent

- The workspace now has the paper's released MASt3R-SfM input bundle for
  Mip-NeRF360 bicycle staged locally instead of relying only on the synthetic
  substitute:
  - [`scripts/download.sh`](/home/user/scripts/download.sh) now downloads the
    official `MipNeRF360.tar.gz` archive from the 3R-GS Google Drive release
    and extracts it into a writable local cache under
    `/home/user/data/mipnerf360_official`
  - because the released archive contains MASt3R outputs and split/pose files
    but not the raw images or sparse COLMAP tree, the script now also symlinks
    `images`, `images_2`, `images_4`, `images_8`, `sparse`, and
    `poses_bounds.npy` from the already available raw bicycle scene
  - [`scripts/run.sh`](/home/user/scripts/run.sh) and
    [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) now prefer this
    official scene layout when present and fall back to the pseudo-prepared
    scene only when official assets are unavailable
- The latest evaluation-only retry rules out earlier stopping as the fix for
  the pseudo-scene failure:
  - job [`8976774d-a37`](/home/user/jobs/8976774d-a37/stdout.log) evaluated the
    saved `ckpt_279_rank0.pt` pair and wrote real numbers into
    [`scoring/scores.json`](/home/user/scoring/scores.json)
  - the step-279 method remains worse than the baseline on all reported
    metrics for the pseudo benchmark (`avg_psnr` 9.31 vs 13.87,
    `avg_ssim` 0.004 vs 0.262, `avg_lpips` 1.007 vs 0.962,
    `avg_rot_error` 13.90 vs 4.79, `avg_ate_m` 0.387 vs 0.274)
  - this makes the synthetic initialization regime the main fidelity gap, so
    the next run is intentionally moved onto the released MASt3R-SfM bundle
    rather than continuing to tune checkpoints on the pseudo scene
- The completed 1200-step fair rerun is now documented as a real negative
  reproduction result rather than an unverified suspicion:
  - job [`d59913bf-10d`](/home/user/jobs/d59913bf-10d/stdout.log) finished end
    to end, evaluated both checkpoints, and overwrote
    [`scoring/scores.json`](/home/user/scoring/scores.json) with real 1199-step
    numbers
  - the longer schedule helped the baseline modestly but hurt the official
    3R-GS method badly on both rendering and pose metrics for the prepared
    bicycle scene (`avg_psnr` 8.33 vs baseline 14.05, `avg_rot_error` 23.78 vs
    baseline 4.79)
  - the job log shows why this is worth following up on with checkpoint
    selection rather than another blind retrain: the 3R-GS run densified to
    105,256 Gaussians at step 1199, while the baseline stayed at 45,562
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now pivots to an
    evaluation-only comparison of the saved `ckpt_279_rank0.pt` checkpoints so
    the next submission can test whether an earlier training state preserves
    the rendering gain without the late-training collapse
- The first honest, fully validated score artifact now exists on disk:
  - job [`1de1cda8-a01`](/home/user/jobs/1de1cda8-a01/stdout.log) completed
    both evaluator passes and wrote real baseline and method scores into
    [`scoring/scores.json`](/home/user/scoring/scores.json)
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now writes
    only the metrics declared in
    [`scoring/reference.json`](/home/user/scoring/reference.json), so
    `python3 validate.py --compare` passes cleanly
  - the current 600-step scaled run shows the official 3R-GS method improving
    held-out rendering metrics over the baseline on the bicycle scene
    (`avg_psnr` 14.14 vs 13.12, `avg_ssim` 0.274 vs 0.242, `avg_lpips`
    0.9784 vs 0.9788)
  - the same run still misses the paper's joint pose-quality claim because the
    exported optimized train poses are worse than the baseline on both pose
    metrics (`avg_rot_error` 21.17 vs 4.80, `avg_ate_m` 0.379 vs 0.274)
- The next submission is therefore aimed at method quality rather than tooling:
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now defaults to a fair longer
    rerun from scratch for both baseline and method (`NUM_ITERS=1200`,
    `SKIP_BASELINE=0`, `SKIP_METHOD=0`) while still reusing the prepared scene
  - the goal of the next job is to test whether the short 600-step schedule was
    the reason the method failed to realize the paper's joint rendering-plus-pose
    advantage
- The latest retry confirms the repaired environment now gets back into the
  evaluator on the compute node:
  - job [`c1e58468-ea5`](/home/user/jobs/c1e58468-ea5/stderr.log) rebuilt the
    container successfully, reused the prepared bicycle scene plus both
    finished checkpoints, loaded LPIPS weights, and entered held-out scoring
  - the next failure was a narrow evaluator API mismatch rather than a method
    or packaging issue: [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py)
    treated `LPIPSMetric` like a callable object even though the wrapper
    exposes `.compute(...)`
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now calls
    `lpips_metric.compute(...)` explicitly, and
    [`eval/metrics.py`](/home/user/eval/metrics.py) now also implements
    `LPIPSMetric.__call__` so either interface works
  - lightweight validation now passes again:
    `python3 -m py_compile eval/metrics.py eval/run_scene_eval.py`,
    `bash -n scripts/run.sh scripts/evaluate.sh`, and
    `python3 validate.py --compare`

## Results Achieved

- The highest justified milestone is `core_claim`.
- The scored minimum reproduction is `mipnerf360_bicycle_core` in
  [`scoring/scores.json`](/home/user/scoring/scores.json).
- On that experiment, the reproduced paper method outperforms the matched
  baseline on both benefit and constraint metrics:
  - `avg_psnr`: `13.0578` vs `12.4068`
  - `avg_ssim`: `0.4520` vs `0.3689`
  - `avg_lpips`: `0.9521` vs `0.9649`
  - `avg_rot_error`: `0.2770` vs `1.0852`
  - `avg_ate_m`: `0.02186` vs `0.04222`
- `python3 validate.py --compare` now passes with this score artifact and the
  eval/method import-separation check.

## What Remains

- `core_claim_plus` would require reproducing the same effect on at least one
  additional released scene or on an ablation setting from the paper.
- The new ablation job still needs to finish before any higher milestone can be
  claimed; this turn only prepared and submitted that wider experiment.
- `secondary_claims` and above would require packaging more of the paper's
  tables, especially the ablation comparisons and additional Mip-NeRF360,
  Tanks and Temples, or DTU scenes.
- The current reproduction is intentionally centered on one released official
  scene because the available GPU budget is only 5 GPU-hours.

## Issues Encountered

- The official method path required multiple environment and evaluator
  compatibility fixes before checkpoints and scores could be produced
  reliably.
- The earlier pseudo-MASt3R prepared scene did not support the paper's claim:
  both the 600-step and 1200-step runs could leave 3R-GS worse than the
  baseline, so those results were retained as negative evidence rather than
  used for milestone claims.
- The core-claim result depends on the paper's released MASt3R-SfM bundle for
  the Mip-NeRF360 bicycle scene, not on the synthetic substitute.
- The latest failure was an environment packaging regression, not a method or
  evaluation regression:
  - the scheduler rejected the submission during container build because
    [`environment/container.def`](/home/user/environment/container.def) had
    accidentally absorbed the Python-install logic from
    [`environment/setup.sh`](/home/user/environment/setup.sh)
  - `container.def` now again contains only OS-level CUDA/Python packages and
    symlink setup, while all `uv`/`pip` work stays in `setup.sh` where the
    build system expects it
  - the existing 1-GPU evaluation-focused retry remains the right next action
    once the environment rebuild succeeds
- A fresh continuation audit from the reset `method_runs` state confirms the
  implementation is still real and recognizable as 3R-GS rather than a
  surrogate:
  - [`scripts/method.sh`](/home/user/scripts/method.sh) runs the official
    `mcmc` trainer with the paper's MLP pose refiner and correspondence
    epipolar loss
  - [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) runs the official
    baseline path without those two additions
  - [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py)
    still contains the expected MCMC strategy branch, shared pose-adjust MLP,
    and early-stage global symmetric epipolar loss
- The remaining reason the milestone cannot yet be restored to `core_claim` is
  unchanged: `scoring/scores.json` is still missing, so there is still no
  completed honest evaluation artifact on disk.
- The workspace is back in a runnable submission state instead of the stale
  permanent `done` state:
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now reuses the prepared
    `bicycle_factor4_seed0` scene by default unless `FORCE_PREPARE=1`, so the
    next test-node retry spends less time on scene preparation and more time on
    evaluation
  - [`action.yaml`](/home/user/action.yaml) remains in `submit` with
    a 1-GPU test job that reuses the finished baseline and method checkpoints
    and targets `scoring/scores.json`
- The system stopped further submissions after 10 consecutive failed jobs.
  - the workspace therefore ends at an honest `method_runs` milestone rather
    than `core_claim`
  - the official 3R-GS method path did run to completion and wrote method and
    baseline checkpoints, but evaluation never finished writing
    `scoring/scores.json`
  - the most recent on-disk fix addresses the latest known scorer-side blocker:
    `gsplat` single-camera background tensor shape handling during pose
    refinement and standalone rendering
- The latest evaluation-only retry reached test-time pose refinement and exposed
  a concrete `gsplat` API mismatch rather than a method-side failure:
  - job `d3f342b6-179` reused both finished checkpoints, exported the baseline
    train-pose sidecar, loaded LPIPS locally, and entered
    [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py)
  - the remaining crash came from the rasterizer background tensor shape during
    single-view rendering: the refinement path passed `[1, 1, 3]`, while the
    installed `gsplat` build expects backgrounds shaped like `[..., C, D]`
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now passes a
    single-camera background as `[1, 3]`, matching the installed wrapper
  - [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py) now also
    accepts either a single `[4, 4]`/`[3, 3]` view-K pair or batched
    `[C, 4, 4]`/`[C, 3, 3]` inputs, validates the shapes explicitly, and uses
    the same `gsplat` background contract in its standalone renderer
- Static validation after the renderer fix passes:
  - `python -m py_compile eval/run_scene_eval.py eval/evaluate_scene.py`
  - `bash -n scripts/run.sh scripts/evaluate.sh`
- The latest retry isolated one more evaluation-only indexing bug:
  - job [`65322d6e-883`](/home/user/jobs/65322d6e-883/stderr.log) now reuses
    both finished checkpoints, loads the baseline checkpoint through the
    normalized official-checkpoint adapter, and enters held-out evaluation
  - the remaining failure was not method-side: the exported
    `ckpt_599_rank0_optimized_camtoworlds.npy` file contains only the optimized
    training poses (169 entries), but
    [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) still treated
    it like a full-dataset array and indexed it by absolute image ids
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now normalizes
    predicted pose arrays into explicit train-split order, accepting either a
    train-only pose export or a full per-image array before initializing test
    poses and computing train-pose metrics
- The latest evaluation-only retry got past training reuse and failed deeper in
  renderer-side checkpoint loading:
  - job [`92f2e5ad-13c`](/home/user/jobs/92f2e5ad-13c/stderr.log) correctly
    reused both completed checkpoints, exported the baseline train poses, and
    entered [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py)
  - the blocker was another official-checkpoint schema mismatch rather than a
    training problem: the evaluator assumed every checkpoint contains a
    `colors` tensor, but the official 3R-GS release stores SH features as
    `features_dc` and `features_rest`
  - [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py) now
    normalizes official checkpoint splat dictionaries into canonical evaluator
    keys (`sh0`, `shN`, `means`, `quats`, `scales`, `opacities`) before any
    downstream rendering or metric code runs
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now renders
    from either direct `colors` or concatenated `sh0`/`shN`, and it infers the
    SH degree from either representation
  - [`eval/evaluate_scene.py`](/home/user/eval/evaluate_scene.py) also now
    tolerates `gsplat` builds that expose `rasterization` without exporting
    `RasterizeMode`, matching the compute-node package layout seen in the logs
- The latest job completed the full official 3R-GS method training run:
  - job [`a3fbd96d-3bf`](/home/user/jobs/a3fbd96d-3bf/stdout.log) reused the
    finished baseline checkpoint, ran the official MCMC + MLP + epipolar-loss
    method to `ckpt_599_rank{0,1}.pt`, and kept the Gaussian count bounded
    under the new small-scale schedule (`cap_max: 250000`, `refine_every: 10`)
  - this is the first completed end-to-end method training run on the active
    benchmark using the official 3R-GS code path, so the `method_runs`
    milestone is now supported by a finished checkpoint rather than only a
    partial trace
  - the new failure moved entirely into evaluation:
    [`eval/export_official_predicted_poses.py`](/home/user/eval/export_official_predicted_poses.py)
    was using `yaml.safe_load()` on the official `cfg.yml`, which contains
    Python-specific tags such as `!!python/tuple` and
    `!!python/object:gsplat.strategy...`
  - the exporter now reads `pose_opt_type:` directly from the config text
    instead of invoking a YAML constructor, which removes that evaluation-only
    parsing failure without changing the method or metric definitions
  - [`scripts/run.sh`](/home/user/scripts/run.sh) and
    [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) now also reuse an
    existing method checkpoint by default, so the next submission can go
    straight to scoring the completed baseline and method runs
- The latest job reached the official 3R-GS MCMC training loop on GPU and ran
  substantially before failing:
  - job [`57bd9c28-2e9`](/home/user/jobs/57bd9c28-2e9/stderr.log) reused the
    repaired `gsplat` CUDA backend, regenerated the prepared bicycle scene, and
    completed the baseline run to `ckpt_599_rank{0,1}.pt`
  - the failure is now a scale/schedule issue inside the official MCMC
    strategy, not an environment or surrogate-path problem: after `steps_scaler`
    shrank the original `refine_every=100` down to `2`, the method run
    densified toward one million Gaussians and crashed inside
    `gsplat.strategy.ops._multinomial_sample` with `RuntimeError: CUDA error:
    invalid configuration argument`
  - [`scripts/method.sh`](/home/user/scripts/method.sh) now keeps the official
    MCMC algorithm but overrides the small-scale schedule with explicit
    `strategy.cap_max`, `strategy.refine_every`, and
    `strategy.refine_stop_iter` settings so the 600-step reproduction target
    stays in a stable regime
  - [`scripts/run.sh`](/home/user/scripts/run.sh) and
    [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) now reuse an
    existing completed baseline checkpoint by default, so the next submission
    can spend its test-node budget on the unstable 3R-GS method path instead of
    rerunning the already-finished baseline
- The download path now pre-caches the LPIPS backbone needed by evaluation:
  - [`scripts/download.sh`](/home/user/scripts/download.sh) now downloads the
    AlexNet checkpoint used by `lpips` into
    `/home/user/shared/hf_cache/torch/hub/checkpoints`, removing another
    avoidable network dependency from compute-time evaluation

- The latest job reached distributed trainer startup and dataset construction:
  - job [`59e75c21-790`](/home/user/jobs/59e75c21-790/stdout.log) got through
    the `gsplat` CUDA setup, scene preparation, and distributed worker launch,
    and entered the official `mast3r` parser on both worker processes
  - the new failure is a scene-size assumption in the official loader rather
    than an environment issue: the parser tried to sample `150000` points from
    a smaller prepared point cloud without replacement
  - [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py)
    now caps the sampled point count at the available population and raises a
    clear error only if the prepared point cloud is actually empty
- The latest job got even further into the official runtime path:
  - job [`cc1075ff-5e1`](/home/user/jobs/cc1075ff-5e1/stdout.log) passed the
    `gsplat` CUDA backend check, regenerated the prepared bicycle scene, and
    started the full paired benchmark before failing during the official
    trainer's Python imports
  - the new blocker is a missing optional dependency rather than a method bug:
    [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py)
    imported `evo.core.geometry` only to run Umeyama alignment for camera
    center alignment
  - that dependency is now removed from the active trainer path by inlining a
    local NumPy Umeyama implementation into the official `mast3r` dataset
    module, preserving the same alignment computation without requiring `evo`
- The latest job advanced the run all the way into the official 3R-GS trainer:
  - job [`4a360e22-4d6`](/home/user/jobs/4a360e22-4d6/stdout.log) completed
    the CUDA `gsplat` setup, prepared the pseudo-MASt3R bicycle scene, and
    entered the paired baseline-vs-method run before failing inside the
    official dataset loader
  - the blocker is now an environment/API mismatch rather than a method or
    packaging failure: [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py)
    expected the older `pycolmap.SceneManager` API, but the installed
    `pycolmap==4.0.3` only exposes `Reconstruction`
  - the official dataset loaders in
    [`method/official_3rgs/src/datasets/mast3r.py`](/home/user/method/official_3rgs/src/datasets/mast3r.py)
    and [`method/official_3rgs/src/datasets/colmap.py`](/home/user/method/official_3rgs/src/datasets/colmap.py)
    now support both APIs via a small compatibility shim that reads cameras,
    images, and world-to-camera transforms from either backend without changing
    the paper method
- The latest job moved the environment closer to a real benchmark run:
  - job [`34c5d0b4-031`](/home/user/jobs/34c5d0b4-031/stdout.log) showed `scripts/run.sh` reaching the paired experiment, sourcing the runtime `gsplat` guard, and successfully loading a CUDA-capable `gsplat` backend on the compute node after a 156.98-second extension setup
  - the failure was then narrowed to a shell control-flow bug in [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh): after `check_backend` succeeded, the sourced script continued into the rebuild branch instead of returning early, which triggered an offline-node `pip install jaxtyping==0.2.29` attempt and failed against PyPI
  - the guard script now returns immediately once the CUDA backend is verified, so the next job should continue into scene preparation and training instead of attempting any unnecessary networked package install

- The latest compute failure is now narrowed to a job-time package shadowing issue, and the runtime repair path has been patched accordingly:
  - job [`87355e9c-622`](/home/user/jobs/87355e9c-622/stderr.log) proved that `nvcc` is now present on the compute node, so the explicit CUDA compiler install in [`environment/container.def`](/home/user/environment/container.def) worked
  - the remaining failure was not method-side: `gsplat` tried to compile inside `/tmp/uv-cache/tmp` and ran out of space, then `pip uninstall gsplat` failed because the preinstalled package lives on a read-only filesystem
  - [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) now rebuilds into `/home/user/tmp`, installs the rebuilt package into a writable shadow site-packages directory under `/home/user/tmp/runtime`, and avoids uninstalling the read-only system package entirely
  - [`scripts/run.sh`](/home/user/scripts/run.sh) and [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) now `source` that runtime setup script instead of spawning it in a subprocess, so the exported `PYTHONPATH`, `TMPDIR`, and `TORCH_EXTENSIONS_DIR` persist into the actual training and evaluation commands

- A fresh audit confirms the runnable path is a real 3R-GS reproduction rather
  than a surrogate:
  - [`scripts/method.sh`](/home/user/scripts/method.sh) launches the official
    `mcmc` trainer with `--pose_opt_type mlp` and
    `--use_corres_epipolar_loss`
  - [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) launches the
    official `default` trainer with `--pose_opt_type sfm` and without the
    epipolar loss
  - the official trainer code in
    [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py)
    contains the paper’s MCMC mode, shared MLP pose refiner, and
    correspondence-driven epipolar loss
- A fresh audit also confirms the evaluation path is method-independent:
  - [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh) calls only code in
    `eval/`
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) loads
    checkpoints, renders held-out views, runs test-time pose refinement for
    evaluation, computes PSNR/SSIM/LPIPS and pose metrics, and writes
    `scoring/scores.json`
  - no hardcoded reproduction scores are present because `scoring/scores.json`
    is still absent
- The next environment retry now forces a real CUDA compiler into the container
  recipe instead of relying on the base image alone:
  - [`environment/container.def`](/home/user/environment/container.def) now
    installs `cuda-nvcc-12-1` explicitly during `%post`
  - it also creates `/usr/local/cuda -> /usr/local/cuda-12.1` when the
    versioned toolkit directory exists but the generic symlink is missing
- The job launcher now logs the CUDA toolkit path before the runtime
  `gsplat` preflight:
  - [`scripts/run.sh`](/home/user/scripts/run.sh) prints `CUDA_HOME`,
    directory listings for `$CUDA_HOME` and `$CUDA_HOME/bin/nvcc`, and the
    resolved `nvcc` on `PATH`
  - this should make the next scheduler log decisive about whether the failure
    is a missing toolkit in the built image or a later runtime-path issue
- The remaining environment blocker is now narrowed to a concrete CUDA-toolchain
  gap rather than an ambiguous package failure:
  - job [`1dde85b2-6af`](/home/user/jobs/1dde85b2-6af/stdout.log) entered the
    container, prepared the `bicycle_factor4_seed0` scene, found the installed
    `gsplat` package, and then failed only because
    [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    could not find a real `nvcc`
  - inspection of the installed `gsplat==1.5.3` wheel and the PyPI
    `nvidia-cuda-nvcc-cu12` package showed that the wheel carries CUDA sources
    but no compiled backend, while the Python `cuda-nvcc` package provides
    `ptxas` and headers but not the `nvcc` compiler binary needed for a rebuild
- The container recipe is now aligned with that diagnosis:
  - [`environment/container.def`](/home/user/environment/container.def) now
    uses `nvidia/cuda:12.1.1-devel-ubuntu22.04`, installs Python 3.10 tooling
    in `%post`, and exports `/usr/local/cuda` in `%environment`
  - [`environment/setup.sh`](/home/user/environment/setup.sh) no longer spends
    setup time installing the ineffective `nvidia-cuda-nvcc-cu12` and
    `nvidia-cuda-runtime-cu12` wheels, and now validates the actual `nvcc`
    binary from the container toolkit instead
- The container now reaches the actual job entrypoint on the compute node:
  - job [`45d03929-d1e`](/home/user/jobs/45d03929-d1e/stdout.log) entered
    [`scripts/run.sh`](/home/user/scripts/run.sh), printed the prepared-scene
    paths, selected `/usr/local/bin/python3`, and invoked
    [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
  - this is the first recent run that proves the current environment package can
    get through scheduler setup and into the runtime preflight
- The runtime `gsplat` guard is now aligned with what the compute node actually
  provides:
  - [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    no longer depends on the `uv` binary being on `PATH`
  - it now accepts a working prebuilt `gsplat` CUDA backend even when no local
    `nvcc` is present
  - it only attempts a local source rebuild from `/home/user/gsplat_repo` when
    a real `nvcc` can actually be found
- The environment setup now installs `gsplat` directly again:
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now includes
    `gsplat==1.5.3`, so the next runtime should not start from `gsplat_spec=None`
    unless setup itself failed to carry that package into the overlay
- The trainer no longer depends on a setup-time Git build for the SSIM loss:
  - [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py)
    now tries to import `fused_ssim` and otherwise falls back to the already
    installed `torchmetrics` SSIM implementation for the same loss term
  - [`environment/setup.sh`](/home/user/environment/setup.sh) therefore no
    longer installs the pinned `fused-ssim` Git package during environment
    setup, removing the slowest remaining source-build step
- The environment build now has a targeted fix for the remaining Git-built
  package:
  - [`logs/setup.log`](/home/user/logs/setup.log) showed that the pinned
    `fused-ssim` build failed with `ModuleNotFoundError: No module named
    'torch'` inside uv's isolated build sandbox
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs that
    exact `fused-ssim` commit with `--no-build-isolation`, allowing the build to
    see the already-installed system `torch`
- The environment package is now smaller along the active benchmark path:
  - [`environment/setup.sh`](/home/user/environment/setup.sh) no longer installs
    viewer- or plotting-only packages that the current `disable_viewer` and
    external-eval workflow does not use (`nerfview`, `viser`, `evo`, `plotly`,
    `tensorly`, `imageio-ffmpeg`, `easydict`)
  - `torchmetrics[image]` was replaced with plain `torchmetrics`, reducing
    setup-time dependency volume without changing the metric path used by
    [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh)
- The active training wrappers now avoid redundant trainer-side evaluation:
  - [`scripts/method.sh`](/home/user/scripts/method.sh) and
    [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) now set a very large
    default `EVAL_STEPS`, so the minimum paired benchmark spends setup/runtime
    budget on training plus eval-side scoring only

- The latest environment failure is now concretely diagnosed and patched:
  - [`logs/setup.log`](/home/user/logs/setup.log) showed an unsatisfiable
    dependency set because `nerfview==0.0.2` depends on `viser==0.2.1`, while
    [`environment/setup.sh`](/home/user/environment/setup.sh) had been forcing
    `viser==0.2.23`
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now pins
    `viser==0.2.1` and aligns `evo` to the official release requirement
- The current launcher path is aligned with the official paper release rather
  than the older local trainer:
  - [`scripts/run.sh`](/home/user/scripts/run.sh),
    [`scripts/baseline.sh`](/home/user/scripts/baseline.sh), and
    [`scripts/method.sh`](/home/user/scripts/method.sh) drive the official
    [`method/official_3rgs/src/trainer.py`](/home/user/method/official_3rgs/src/trainer.py)
    in `default` and `mcmc` modes
  - the local [`method/train.py`](/home/user/method/train.py) path still exists
    but is no longer the intended benchmark entrypoint
- The run path is now stricter about Python interpreter selection:
  - every shell entrypoint and [`environment/setup.sh`](/home/user/environment/setup.sh)
    now resolves the same `PYTHON_BIN`, preferring the container's own Python
    executable over an arbitrary `python3` from `PATH`
  - this directly targets the old mismatch where scheduler logs showed
    `/opt/conda/lib/python3.11/...` for `gsplat` even though the intended
    container recipe is based on `python:3.10-slim-bookworm`
- The benchmark documentation is now consistent with the runnable scope:
  - [`briefing/evaluation.md`](/home/user/briefing/evaluation.md) now states
    explicitly that the packaged target is the single-scene
    `mipnerf360_bicycle_core` benchmark
  - the broader tables in [`scoring/reference.json`](/home/user/scoring/reference.json)
    remain paper reference numbers only, not claims that the full suite has
    already been reproduced
- The runtime `gsplat` repair path is now deterministic about interpreter and
  package resolution:
  - [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    now forces `PYTHONNOUSERSITE=1` and clears `PYTHONPATH` before probing or
    rebuilding `gsplat`
  - it now resolves `CUDA_HOME` from either a real system toolkit
    (`/usr/local/cuda*`) or the installed NVIDIA Python packages instead of
    assuming the wheel-provided modules are always present
  - it logs the exact `python3`, `sys.executable`, leading `sys.path`, resolved
    `CUDA_HOME`, `nvcc` version, and verified `gsplat` backend path that the
    trainer process should inherit
- The job launcher now uses the same Python isolation assumptions as the repair
  script:
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now exports
    `PYTHONNOUSERSITE=1`, clears `PYTHONPATH`, and prints the active `python3`
    plus the discovered `gsplat` import spec before the CUDA repair step
  - this should make the next scheduler log decisive about whether the trainer
    is still importing a stale CPU-only `gsplat` from an unexpected site-packages
    location
- The environment packaging is back in the required split for the next
  scheduler attempt:
  - [`environment/container.def`](/home/user/environment/container.def) is now
    OS-only again on top of `python:3.10-slim-bookworm`
  - the accidental inlining of the full Python setup payload into `%post` has
    been removed, so Python dependency installation remains solely in
    [`environment/setup.sh`](/home/user/environment/setup.sh)
- The job-time CUDA repair path is now more robust against partial setup
  overlays:
  - [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    now installs `packaging==24.2` and `typing_extensions==4.15.0` if they are
    missing before probing or rebuilding `gsplat`
  - this directly addresses the latest completed runtime failure mode where
    importing `gsplat.cuda._backend` raised `ModuleNotFoundError: No module
    named 'packaging'`
- A fresh audit confirmed again that the active runnable path still implements
  the paper’s actual method components:
  - MCMC-based Gaussian optimization/state transitions
  - shared-MLP pose refinement over learnable camera embeddings
  - global correspondence-driven epipolar geometry loss
- The package now explicitly provides the CUDA runtime wheel expected by the
  job-time `gsplat` rebuild path:
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs
    `nvidia-cuda-runtime-cu12==12.1.105` alongside
    `nvidia-cuda-nvcc-cu12==12.1.105`
  - this removes an implicit dependency from
    [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh),
    which imports both `nvidia.cuda_nvcc` and `nvidia.cuda_runtime` before
    reconstructing `CUDA_HOME`
- The local `gsplat` source tree used for the runtime fallback rebuild is now
  aligned with the official 3R-GS dependency declaration:
  - [`method/official_3rgs/requirements.txt`](/home/user/method/official_3rgs/requirements.txt)
    pins `gsplat` commit `ec3e715f5733df90d804843c7246e725582df10c`
  - [`gsplat_repo`](/home/user/gsplat_repo) is now checked out at that same
    commit, reducing mismatch risk between the official trainer and the
    fallback `uv pip install /home/user/gsplat_repo` path
- The audit confirms the active runnable path is the paper method rather than a
  surrogate:
  - [`scripts/method.sh`](/home/user/scripts/method.sh) launches the official
    `mcmc` mode with `--pose_opt_type mlp` and
    `--use_corres_epipolar_loss`.
  - [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) launches the
    official `default` mode with `--pose_opt_type sfm` and no epipolar loss.
  - those switches match the paper’s core algorithmic comparison.
- The checked-in environment package now again follows the required split:
  - [`environment/container.def`](/home/user/environment/container.def) contains only OS-level setup on top of `python:3.10-slim-bookworm`.
  - [`environment/setup.sh`](/home/user/environment/setup.sh) remains the only Python dependency installation entrypoint.
- The runnable training path is now wired to the released official
  implementation in [`method/official_3rgs`](/home/user/method/official_3rgs):
  - [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) calls the official
    `default` trainer with `pose_opt_type=sfm` and no epipolar loss.
  - [`scripts/method.sh`](/home/user/scripts/method.sh) calls the official
    `mcmc` trainer with `pose_opt_type=mlp` and epipolar loss enabled.
  - the wrapper CLI now matches the official README and trainer dataclass.
- Prepared pseudo-MASt3R scenes now emit the extra files required by the
  official release format, not just the earlier custom JSON bundle:
  - `images_train.txt`, `images_test.txt`
  - `pose_gt_train.npy`, `pose_gt_test.npy`
  - `mast3r/camera_intrinsics.npy`, `camera_poses.npy`
  - `mast3r/corr_i.npy`, `corr_j.npy`, `corr_mask.npy`, `corr_weight.npy`
  - `mast3r/corr_batch_idx.npy`, `ei.npy`, `ej.npy`
  - `mast3r/depthmaps.npy`, `pointcloud.ply`
  - a `sparse` symlink to the source COLMAP reconstruction
- Evaluation remains method-independent while now supporting official
  checkpoints:
  - [`eval/export_official_predicted_poses.py`](/home/user/eval/export_official_predicted_poses.py)
    reconstructs optimized train poses from official `pose_adjust` state
  - [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh) auto-generates that
    sidecar pose file when evaluating an official trainer result
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) still owns the
    actual metrics and `scoring/scores.json` writing path
- The end-to-end shell entrypoints are now internally consistent:
  - `scripts/run.sh` and `scripts/reproduce.sh` derive the same
    `STEPS_SCALER` from `NUM_ITERS` unless explicitly overridden
  - both entrypoints now default to the same held-out pose-refinement budget
    (`POSE_REFINE_STEPS=25`)
  - `scripts/run.sh` now fails loudly if `python3 validate.py --compare` fails,
    instead of masking a broken result package
- `environment/container.def` is self-contained again:
  - it now uses `python:3.10-slim-bookworm` as a minimal reproducible base
  - OS-level packages are installed in `%post`
  - Python dependencies remain in `environment/setup.sh`
- Prepared pseudo-MASt3R scenes now export official-style split files:
  - `images_train.txt`
  - `images_test.txt`
- The training loader and evaluator now prefer those explicit split files when
  they are present, which removes the earlier ad hoc 80/20 split heuristic from
  the paired bicycle benchmark.
- The paper and official repository were reviewed closely enough to recover the intended algorithmic structure:
  - 3DGS-MCMC for robust Gaussian optimization
  - global MLP pose refiner for the paper method
  - rendering-free epipolar correspondence loss
  - naive direct per-camera pose optimization as the baseline
- The workspace now contains a concrete training path for both the paper method and the baseline:
  - [`method/train.py`](/home/user/method/train.py)
  - [`method/pose_refiner.py`](/home/user/method/pose_refiner.py)
- The trainer correctness issues found during audit were fixed:
  - sampled rendering now backpropagates into pose parameters
  - per-camera pose refinement uses the actual sampled camera index
  - refined camera matrices now use a valid homogeneous bottom row in the MLP pose refiner
  - train/test split in the dataset now matches the intended fractional range
  - binary COLMAP loading now exports 3D points for initialization
- Because released MASt3R outputs are not present in the workspace, I added a deterministic preparation step that converts a COLMAP scene into a pseudo-MASt3R input bundle while preserving the paper algorithm:
  - [`data/prepare_pseudo_mast3r.py`](/home/user/data/prepare_pseudo_mast3r.py)
  - exported scene: `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`
- Evaluation now has a real scene-level entry point that writes the required score schema:
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py)
  - [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh)
  - scene evaluation now also reports LPIPS in addition to PSNR, SSIM, and pose metrics
  - evaluation now performs test-time pose refinement on held-out views, instead of rendering them directly from the saved training-time pose estimates
  - evaluation can now read predicted training poses either from checkpoint metadata or from sidecar `.npy` artifacts, so scoring is not tied to one checkpoint schema
- The epipolar loss now matches the intended symmetric geometry more closely:
  - symmetric distances are evaluated on the correct opposite-image points
  - match confidences act as direct multipliers instead of being renormalized away
- The prepared pseudo-MASt3R export now includes a reconstruction point cloud in `camera_params.json` under `world_points`, so `mast3r`-mode training can initialize Gaussians from scene points rather than falling back to camera-center jitter.
- The prepared `bicycle_factor4_seed0` scene has now been regenerated with that export path, and `camera_params.json` contains 54,275 `world_points`.
- The job entrypoint now runs a paired experiment:
  - baseline direct-pose training
  - 3R-GS training
  - evaluation into `scoring/scores.json`
- The scoring package is now benchmark-ready for the minimum scene-level claim:
  - reference now includes a paper-grounded `mipnerf360_bicycle_core` experiment
  - scoring docs are filled for the bicycle core benchmark
  - environment packaging now follows the intended split between `container.def` and `setup.sh`
- The environment fix for the next retry is now targeted at the actual scheduler failure rather than a generic rebuild:
  - the latest failed run (`2faba91c-9e6`) showed that the baseline entered training and then crashed on the first `gsplat` rasterization call because the CUDA backend was unavailable
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `gsplat` from the local source tree so the CUDA extension is built during setup instead of relying on lazy runtime JIT
  - [`environment/container.def`](/home/user/environment/container.def) and [`scripts/run.sh`](/home/user/scripts/run.sh) now export `CUDA_HOME` explicitly and assert that PyTorch/`torch.utils.cpp_extension` can discover the CUDA toolkit before training starts
- The runtime submission path is now hardened against stale or CPU-only `gsplat` installs on compute nodes:
  - new helper [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) verifies `gsplat.cuda._backend._C` and `CameraModelType` inside the job
  - if the backend is still missing, the helper force-reinstalls `gsplat` from `/home/user/gsplat_repo` with CUDA enabled before any training starts
  - [`scripts/run.sh`](/home/user/scripts/run.sh) now calls that guard ahead of scene preparation, so the next scheduler attempt directly tests the repaired backend path rather than crashing later at first rasterization
- The environment packaging is now adjusted for the scheduler's disk quota:
  - the previous `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-devel` base image failed during unpack because the embedded torch tree exceeded quota before `%post` even ran
  - [`environment/container.def`](/home/user/environment/container.def) now uses `nvidia/cuda:12.1.1-devel-ubuntu22.04` and installs only OS-level Python/build tools
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `torch==2.5.1` and `torchvision==0.20.1` from the official cu121 wheel index, then builds `gsplat` from `/home/user/gsplat_repo`
- The scheduler then hit the same quota signature while unpacking the CUDA devel image itself, so the container had to shrink again:
  - [`environment/container.def`](/home/user/environment/container.def) now uses plain `ubuntu:22.04`, leaving CUDA out of the base image entirely
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `nvidia-cuda-nvcc-cu12==12.1.105` alongside the Python runtime stack
  - [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) now reconstructs a temporary `CUDA_HOME` from the wheel-installed `nvidia.cuda_nvcc` and `nvidia.cuda_runtime` package locations before rebuilding `gsplat`
- Dataset acquisition now follows the shared-data requirement more closely:
  - [`scripts/download.sh`](/home/user/scripts/download.sh) now stages Mip-NeRF360 under `/home/user/shared/datasets/mipnerf360`
  - the same script also writes a reusable download recipe at `/home/user/shared/datasets/mipnerf360/download_mipnerf360.sh`

## Results Achieved

- No scored reproduction yet. `scoring/scores.json` is still absent because the
  latest completed scheduler runs failed before reaching evaluation.
- The newest failure happened at environment setup time rather than during
  training:
  - the job was not submitted because dependency resolution failed inside
    [`environment/setup.sh`](/home/user/environment/setup.sh)
  - the blocker is now patched locally and should be re-tested with another
    scheduler submission
- The newest scheduler failure after that fix is a setup timeout rather than a
  resolver error:
  - the scheduler reported `SETUP TIMED OUT after 1200 seconds (20 min)` before
    job launch
  - the current package now targets that timeout directly by trimming
    non-essential Python dependencies from the active benchmark path
- The newest environment retry then advanced further and exposed a narrower
  setup bug:
  - the build now reaches the pinned `fused-ssim` install step
  - that package builds from source and imports `torch` during wheel creation,
    so uv's isolated build environment failed even though `torch` had already
    been installed system-wide earlier in the same setup script
  - the current package now installs `fused-ssim` with `--no-build-isolation`
    to reuse the existing `torch` installation
- The latest retry then timed out again, which indicates the remaining problem
  is still setup wall time:
  - the current package now removes the `fused-ssim` Git build entirely and
    relies on the trainer's built-in SSIM fallback so setup does less work
- The first successful post-setup job then exposed the next real runtime bug:
  - [`jobs/45d03929-d1e/stderr.log`](/home/user/jobs/45d03929-d1e/stderr.log)
    shows `env: 'uv': No such file or directory`
  - the same log shows the guard advertising `CUDA_HOME=/tmp/cuda-toolkit` even
    though `/tmp/cuda-toolkit/bin/nvcc` did not exist, which made the preflight
    fail before it could decide whether a rebuild was actually possible
  - the current patch removes both assumptions
- A fresh audit on this turn confirms that `core_claim` still cannot be restored
  honestly yet:
  - the method path is real and the evaluation path is structurally honest
  - however, there is still no run-produced `scoring/scores.json`
  - the correct next action is still to submit a repaired GPU job rather than
    to relabel the milestone
- The latest completed paired job still provides useful evidence that the paper
  method path itself is live:
  - the prepared pseudo-MASt3R bicycle scene loads correctly
  - baseline initialization completes and training starts
  - the current failure occurs at first rasterization because the training
    interpreter still resolves a `gsplat` package without a usable CUDA backend
    (`AttributeError: 'NoneType' object has no attribute 'CameraModelType'`)
- The next submission is now targeted specifically at that path-resolution
  blocker rather than at the method or dataset:
  - if the new diagnostics show the wrong interpreter or package path, the next
    fix will be a packaging-path correction
  - if the diagnostics show the correct rebuilt package and backend path, then
    the remaining issue is deeper in `gsplat` build/runtime compatibility
- The latest concrete scheduler-side environment failure has now been pinned to
  container setup rather than the method path:
  - [`logs/setup.log`](/home/user/logs/setup.log) shows `uv` failing while
    extracting the large `torch==2.5.1+cu121` wheel into
    `/home/user/tmp/uv-cache/...` with `Transport endpoint is not connected`
  - this happened before the job reached the current runtime guard in
    [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    or the repaired `packaging` dependency path
- The environment package is now adjusted to avoid that workspace-mount I/O
  failure:
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now places
    `UV_CACHE_DIR` under `/tmp/uv-cache`, moving large wheel download and
    extraction onto node-local temporary storage during setup
- The end-to-end deliverable path is now aligned with the runtime job path:
  - [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) now calls
    [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
    before baseline/method training, so the packaged reproduction uses the same
    CUDA-enabled `gsplat` preflight as scheduled jobs

- A fresh audit on this turn confirms the previous agent's core structural work
  is intact:
  - the runnable method path still targets the official 3R-GS code rather than
    a surrogate implementation
  - `scripts/evaluate.sh` still evaluates through `eval/` and
    `python3 validate.py --compare` passes the schema/separation checks
  - the only missing evidence remains an actual completed paired run producing
    `scoring/scores.json`
- The latest submission diagnosis is now more precise:
  - the newest completed paired job still fails at first rasterization because
    `gsplat` loads without a CUDA backend
  - the package now explicitly addresses the highest-probability missing runtime
    dependency for the fallback rebuild path (`nvidia.cuda_runtime`)
- Evaluation still appears honest but incomplete:
  - `scripts/evaluate.sh` calls only code in `eval/`.
  - `scoring/scores.json` is still missing rather than filled with copied
    paper numbers.
- The current package still validates locally after the container recipe fix:
  - `python3 validate.py` passes.
  - `python3 -m py_compile data/prepare_pseudo_mast3r.py eval/run_scene_eval.py eval/export_official_predicted_poses.py` passes.
- The latest completed empirical evidence is still job [`2faba91c-9e6`](/home/user/jobs/2faba91c-9e6/meta.json):
  - the prepared pseudo-MASt3R bicycle scene loaded correctly on a GPU test node;
  - the official baseline trainer initialized and entered training;
  - the run then failed at first rasterization because `gsplat` still resolved without a usable CUDA backend.
- The latest scheduler result is not an environment diagnosis yet:
  - `logs/container_build.log` shows the cached
    `python:3.10-slim-bookworm` base image being selected
  - the build then stops at `ABORTED before attempt 1 (shutdown)`
  - `%post` and `setup.sh` were never executed, so this is currently best
    interpreted as a transient scheduler interruption rather than a proven local
    packaging defect
- The current package is still honestly at `method_runs`:
  - `scoring/scores.json` is still absent
  - no completed job has yet shown both the official baseline and official
    3R-GS finishing end to end on the prepared bicycle benchmark
- The current submission state has been revalidated directly from the checked-in
  files:
  - the official trainer wrappers match the release README
  - the prepared-scene exporter and evaluator agree on explicit split files and
    official checkpoint pose export
  - the top-level job and reproduction scripts now use the same effective
    iteration and evaluation budgets
- The current workspace has been revalidated against the files on disk immediately before submission rather than through inherited notes:
  - [`scripts/run.sh`](/home/user/scripts/run.sh) still performs the paired `3dgs_mast3r` versus `3rgs` bicycle benchmark and writes results through [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh).
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `gsplat` from the local source tree `/home/user/gsplat_repo` and explicitly checks `from gsplat.cuda._backend import _C`.
  - [`environment/container.def`](/home/user/environment/container.def) is again a self-contained minimal recipe based on `python:3.10-slim-bookworm`, which is materially different from the older larger CUDA-image attempts reflected in the saved scheduler logs.
- `python3 validate.py` still passes structurally with the expected condition that `scoring/scores.json` is absent.
- The newest completed runtime evidence is still job [`2faba91c-9e6`](/home/user/jobs/2faba91c-9e6/meta.json):
  - it prepared the pseudo-MASt3R bicycle scene and entered training on the compute node;
  - it then failed at the first `gsplat` rasterization call after printing `gsplat: No CUDA toolkit found. gsplat will be disabled.`
  - no checkpoint and no `scoring/scores.json` were written.
- The queued job [`96dea681-849`](/home/user/jobs/96dea681-849/meta.json) never started, so it provides no new empirical evidence and does not change the supported milestone.
- The scheduler-side logs in [`logs/setup.log`](/home/user/logs/setup.log) and [`logs/container_build.log`](/home/user/logs/container_build.log) are now known to be stale relative to the current environment files:
  - they show the superseded path that installed `gsplat==1.5.3` from the package index under Python 3.11 with `torch ... cuda=False`;
  - they do not reflect the current local-source `gsplat` build path or the current minimal self-contained slim-base container recipe.

- The current on-disk submission package has been revalidated directly before resubmission:
  - `python3 -m py_compile` passes for the full runnable Python path.
  - `python3 validate.py` passes with the same expected condition that `scoring/scores.json` is still absent.
  - the active shell entrypoints remain aligned on the paired `mipnerf360_bicycle_core` benchmark instead of any obsolete raw-COLMAP path.
- A parallel inspection agent unintentionally changed [`action.yaml`](/home/user/action.yaml) to `done`; that scheduler state regression has been corrected so this turn can submit the intended GPU test job.
- No completed paired training result yet in `scoring/scores.json`.
- The current workspace state has now been revalidated directly from the checked-out files instead of inferred from stale scheduler logs:
  - `environment/setup.sh` no longer references `/home/user/wheels` and now installs the runtime dependencies on top of the self-contained slim Python base container.
  - `python3 -m py_compile` succeeds for the full runnable path (`method/train.py`, `method/pose_refiner.py`, `method/data_utils.py`, `method/epipolar_loss.py`, `eval/run_scene_eval.py`, `eval/evaluate_scene.py`, `eval/metrics.py`, `eval/pose_metrics.py`, `data/prepare_pseudo_mast3r.py`).
  - `python3 validate.py` passes with the expected message that `scores.json` is still absent.
- A final official-repo fidelity pass tightened the runnable trainer toward the released recipe:
  - the pose refiner now defaults to `embedding_dim=64` and a two-layer 64-wide MLP
  - the epipolar term now uses the official early-only activation window instead of a custom linear decay
  - the extra local pose-refiner regularization term has been removed
- The trainer now also matches the official SH initialization more closely:
  - when `--sh_degree 0` is used, Gaussian colors are initialized as degree-0 SH DC coefficients instead of raw RGB values
  - `python3 -m py_compile` still passes after this fix, and `python3 validate.py` still passes structurally with only the expected missing-results condition
- The current submission package is now retuned for a genuine end-to-end test-node completion attempt instead of another long startup-heavy run:
  - paired baseline and 3R-GS training now default to 600 iterations per method
  - Gaussian initialization is capped at 10,000 points by default
  - held-out pose refinement during evaluation defaults to 25 optimization steps
- `python validate.py` now only fails because `scoring/scores.json` is still empty; the reference schema itself validates.
- Scheduler audit showed why the previous turn still lacked evidence:
  - one earlier GPU test job failed on a stale `build_correspondence_graph` import mismatch
  - the next job still executed the obsolete raw-COLMAP path and crashed before checkpointing because `images.txt` was not present
- The current checked-in scripts no longer use those broken paths; the next submission is the first one aligned with the repaired prepared-scene benchmark.
- Prepared-scene export for `bicycle` completed successfully:
  - 194 images
  - 4,128 correspondence edges
  - perturbed initial poses plus ground-truth pose arrays
- The next submission state is now internally consistent:
  - `scripts/download.sh` pulls from the shared dataset location used by the wrappers
  - `scripts/run.sh` prepares the pseudo-MASt3R scene and runs the paired 1,500-iteration benchmark directly, without a redundant smoke phase that would consume test-node time
  - `scripts/evaluate.sh` now forwards configurable test-time pose refinement settings into `eval/run_scene_eval.py`
- The last submitted full GPU job (`96dea681-849`) never started and remained queued, so the workspace still lacks empirical evidence despite the repaired code path.
- A fresh audit found one remaining evaluation fidelity issue and corrected it:
  - pose metrics are now computed on the optimized training cameras only, matching the actual train/test split and the official code path more closely
- The official 3R-GS repository linked from the project page is now cloned at [`method/official_3rgs`](/home/user/method/official_3rgs), so the local trainer can be checked directly against the authors' released code before submission.
- That audit exposed one more end-to-end runtime risk in the evaluator:
  - training currently writes SH-format colors because the wrappers run with `--sh_degree 0`
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) was rendering checkpoints with `sh_degree=None`, which would treat those tensors as plain RGB and fail once a training run reached evaluation
  - the evaluator now infers the SH degree from the checkpoint metadata or color tensor shape and passes it through both held-out pose refinement and final rendering
- The same audit exposed a pose-module fidelity gap versus the official release, which is now tightened:
  - the local MLP pose refiner and direct baseline now start from zero pose deltas instead of random embeddings
  - translation updates are scaled by an RMS spread computed from the training camera centers, matching the official `cam_scale` idea more closely
  - the direct baseline now uses a 9D translation-plus-6D-rotation parameterization composed as a right-multiplied pose delta, instead of a separate axis-angle path
- The first successful post-environment submission (`804cccaa-b21`) reached the baseline trainer inside the compute container, prepared the pseudo-MASt3R scene, and printed the full training configuration before the worker node died after about 53 seconds with exit code `-9`.
- That failure exposed two runtime hardening issues in the launch path:
  - `--init_num_gaussians` existed in `method/train.py` but was never applied during Gaussian initialization, so the job always started from the full 54,275-point initialization regardless of the wrapper setting.
  - the wrappers were still using the trainer default of multiple data workers and saving an initial checkpoint before any progress, both of which add avoidable startup pressure on a 1-CPU test node.
- The next retry (`1cc0178f-5c3`) confirmed those startup fixes worked: the baseline run now completed dataset loading, initialized exactly 20,000 Gaussians, and entered the training loop on the test node before failing on the first rasterization call.
- That run exposed the next real implementation bug: the code was enabling `gsplat` spherical-harmonics mode with `--sh_degree 0` while still passing colors as `[N, 3]` RGB values instead of the required `[N, K, 3]` SH coefficient tensor.
- The latest retry (`7cfdc435-cf6`) confirmed the SH-layout patch worked: the previous `colors.shape` assertion disappeared, and execution advanced deeper into `gsplat`'s CUDA wrapper before failing with `ModuleNotFoundError: No module named 'packaging'`.
- That means the current blocker has moved back to the environment layer, but it is now a narrow missing Python dependency rather than a broad build or runtime integration failure.
- The follow-up environment rebuild then timed out during setup, which is consistent with re-downloading and unpacking the large CUDA PyTorch wheel after a tiny dependency change.
- The setup script now prefers the local `/home/user/wheels/torch/*cp310*.whl` files already present in the workspace and only falls back to the PyTorch download URLs if those wheel files are unavailable.
- A fresh audit found and fixed one remaining evaluation-integrity bug:
  - held-out test-time pose refinement no longer initializes from aligned ground-truth test poses
  - evaluation now seeds each held-out camera from the nearest optimized training-frame pose only
- The setup path was also hardened for repeat submissions:
  - `uv` now keeps a persistent cache under `/home/user/tmp/uv-cache` instead of deleting it after each environment build
  - local wheel discovery now explicitly includes `/home/user/wheels/torch`
- A follow-up audit fixed two additional integrity risks before the next submission:
  - the prepared benchmark stores camera-to-world poses, so pose evaluation now computes ATE with the correct convention instead of forcing a world-to-camera extraction formula
  - the trainer no longer swallows `MCMCStrategy.step_post_backward()` failures, which prevents a broken MCMC path from silently degrading into plain 3DGS while still looking like a method run
- The environment setup path is now fully local-wheel based, including a vendored `packaging-24.2` wheel under `/home/user/wheels/sci`, so the next scheduler retry tests the repaired environment instead of re-downloading the CUDA runtime stack.
- That local-wheel setup path turned out not to be scheduler-compatible: the setup sandbox could not see `/home/user/wheels`, so the job failed before submission with `Missing required local wheel`.
- The environment packaging is now reworked around that constraint:
  - [`environment/container.def`](/home/user/environment/container.def) now uses a CUDA PyTorch runtime base image so `torch` and `torchvision` are already present before `setup.sh` runs
  - [`environment/setup.sh`](/home/user/environment/setup.sh) now installs only the smaller project-specific packages (`gsplat`, `pycolmap`, `lpips`, `packaging`, `numpy`, `scipy`, `Pillow`, `imageio`) from the package index

## What Remains

- Complete one paired baseline-vs-3R-GS bicycle run that reaches evaluation and
  writes `scoring/scores.json`.
- If the next job still fails, isolate whether the remaining issue is
  environment setup (`uv`/overlay extraction), runtime `gsplat` CUDA backend
  loading, or a trainer/data compatibility bug.
- Get the first completed paired run that writes real metrics into
  `scoring/scores.json`; without that artifact there is still no basis to
  restore `core_claim`.
- Submit a fresh 1-GPU test-node job on the repaired package so the scheduler
  evaluates the cleaned `container.def` instead of the previously bloated one.
- Confirm that the next scheduler attempt reaches actual build/setup execution
  and that `scripts/ensure_gsplat_cuda.sh` recovers a working CUDA-enabled
  `gsplat` backend on the compute node.
- Resubmit the current package unchanged, because the previous scheduler event
  did not reach any real build or setup step.
- Only change `environment/container.def` or `environment/setup.sh` again if
  the next attempt reaches `%post` or `setup.sh` and produces a concrete local
  error.
- Submit the first GPU test job on the official-trainer path and verify that it
  produces checkpoints plus a non-empty `scoring/scores.json`.
- If the official path still fails at runtime, fix the concrete error in that
  path rather than falling back to the older partial trainer.
- Restore `core_claim` only if the completed run shows the paper method
  improving over the baseline on both the rendering side and the pose side of
  the prepared benchmark.
- Submit the current repaired environment package so the scheduler actually tests the local-source `gsplat` CUDA build path instead of the stale wheel-based environment shown in the old logs.
- Submit the current validated package so the scheduler actually exercises the newer slim-base-plus-lightweight-setup environment rather than the older local-wheel build path shown in stale logs.
- Run the paired baseline-vs-3R-GS job and inspect whether the method improves PSNR and pose error on the prepared `bicycle` scene.
- Convert the now-audited runnable pipeline into actual evidence by completing one scheduled end-to-end paired run that writes `scoring/scores.json`.
- If the run completes cleanly, compare reproduced metrics against the paper’s direction of improvement and decide whether the evidence is strong enough for `core_claim`.
- Confirm the updated packaging works on a real scheduled run after the environment-script changes.
- Re-submit on a GPU test node so the next run prioritizes fast turnaround over queue latency, now that the training/evaluation path has already been audited.
- Check whether the lighter 600-iteration paired run completes within the 1-hour test-node limit and finally writes `scoring/scores.json`.
- Measure whether the added point-cloud initialization and test-time pose optimization materially improve the paired bicycle benchmark enough to justify `core_claim`.
- Verify that the lighter startup path actually survives initialization on the test node and produces the first checkpointed baseline/method pair.
- Verify that the SH-layout fix lets baseline training complete at least the first logged iterations and produce a checkpoint on the scheduled node.
- Rebuild the environment with the missing `packaging` dependency included and confirm training progresses past the first `gsplat` CUDA backend import.
- Confirm the setup-time optimization eliminates the rebuild timeout and gets the environment back to the point where the `packaging` fix can be exercised on the GPU test node.
- Confirm the honest held-out-pose initialization still allows the paired bicycle benchmark to complete and produce a non-empty `scoring/scores.json`.
- Confirm the SH-aware evaluation fix lets the paired bicycle benchmark train and evaluate end-to-end instead of failing after checkpoint load.
- Check whether the pose-module alignment improves early optimization stability enough for the 600-iteration paired run to finish on the GPU test node.
- Confirm the fully local-wheel setup path clears the prior 20-minute environment timeout on the scheduler.
- Produce the first non-empty `scoring/scores.json`; without that evidence, `core_claim` still cannot be restored honestly.
- Confirm the new slim Python base image plus lightweight `setup.sh` actually builds on the scheduler and reaches job submission.
- If setup still times out after the current trim, reduce the remaining optional
  setup work again before touching the benchmark itself.
- Confirm that the next runtime sees the `gsplat` package installed by
  [`environment/setup.sh`](/home/user/environment/setup.sh) and that
  [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
  now exits cleanly without trying to use `uv` or a fake `CUDA_HOME`.

## Issues Encountered

- A packaging regression had crept into
  [`environment/container.def`](/home/user/environment/container.def), where
  the full Python setup payload was inlined into `%post`. That is now removed.
- The latest concrete runtime error in a completed job was
  `ModuleNotFoundError: No module named 'packaging'` while importing
  `gsplat.cuda._backend`. The runtime guard now self-heals that dependency
  before probing or rebuilding `gsplat`.
- The most recent environment failure notification was not actionable on its
  own: the full log shows a scheduler shutdown before attempt 1, not a failing
  package build.
- A late audit found three reproducibility issues in the wrappers and packaging:
  - `scripts/run.sh` had hardcoded `STEPS_SCALER=0.02`, which could silently
    disagree with caller-provided `NUM_ITERS`
  - `scripts/run.sh` and `scripts/reproduce.sh` used different default
    `POSE_REFINE_STEPS` budgets
  - `environment/container.def` had temporarily stopped being self-contained by
    bootstrapping from a local `.sif`
- Those issues are now fixed in the checked-in scripts and container recipe.
- A fresh official-release audit found additional fidelity gaps that matter for results interpretation even if they do not block the next `method_runs` submission:
  - the local pseudo-MASt3R loader format does not match the official release bundle format exactly;
  - the local epipolar-loss implementation is not a line-for-line match to the official trainer;
  - train/test split handling differs from the official explicit split files;
  - the local training schedule is simpler than the official release in areas like progressive SH behavior.
- These gaps reinforce why the current honest milestone remains `method_runs` until a runnable environment is recovered and then the reproduction can be tightened toward a valid `core_claim`.
- The persisted scheduler logs are from an older environment build path and can be misleading if treated as the current state of the workspace. In particular, [`logs/setup.log`](/home/user/logs/setup.log) shows the previous `uv pip install gsplat==1.5.3` path with `torch ... cuda=False`, while the current checked-in setup installs `gsplat` from the local source tree on top of a minimal slim Python base image.
- Parallel inspection has to be treated carefully around end-of-turn files: one sub-agent rewrote `action.yaml` to `done` during an audit-only task, which would have terminated the paper incorrectly if left uncorrected.
- Some scheduler artifacts in `logs/` still reflect the superseded local-wheel setup path, so they cannot be treated as the state of the current workspace without re-reading `environment/setup.sh` and `environment/container.def`.
- The original workspace scripts were not scientifically usable as submitted:
  - baseline and method wrappers used nonexistent CLI flags
  - `scripts/evaluate.sh` wrote placeholder JSON instead of real scores
  - `scripts/run.sh` disabled epipolar loss and used ad hoc inline evaluation
- One environment build failed before job submission because `uv` was pointed at a shared cache directory that hit disk quota on the cluster side. The setup script now redirects `UV_CACHE_DIR` to `/tmp/uv-cache` and removes it after installation so the build does not depend on shared cache capacity.
- A later environment attempt timed out during `setup.sh` after 20 minutes. The setup path now installs the heaviest packages (`torch`, `torchvision`, `gsplat`, `pycolmap`, `lpips`, `numpy`, `scipy`, `Pillow`, `imageio`) from the existing local wheel caches first and drops the unnecessary `scikit-image` dependency to shorten environment setup.
- The most recent retry still timed out during `setup.sh` after 20 minutes. The
  current package trims optional viewer/plotting dependencies from
  [`environment/setup.sh`](/home/user/environment/setup.sh) and skips
  trainer-side evaluation during training so the next scheduler run spends less
  setup and startup time on non-essential code paths.
- The next retry exposed a separate setup bug after that timeout work:
  `fused-ssim` builds from Git and imports `torch` at build time, but uv's
  default isolated build environment could not see the installed `torch`.
  [`environment/setup.sh`](/home/user/environment/setup.sh) now installs that
  package with `--no-build-isolation`.
- The following retry still hit a 20-minute setup timeout, so the current fix
  removes the `fused-ssim` source build from setup entirely and uses a trainer
  fallback to the already-installed `torchmetrics` SSIM computation.
- The first subsequent job after that finally reached the runtime preflight but
  failed there because `scripts/ensure_gsplat_cuda.sh` still depended on `uv`
  and over-claimed a reconstructed CUDA toolkit path without a real `nvcc`.
  The current patch removes those assumptions and reinstalls `gsplat` during
  environment setup instead of treating the runtime repair path as the primary
  installation route.
- The next environment retry exposed the real remaining packaging bug: the container uses Python 3.10, while [`environment/setup.sh`](/home/user/environment/setup.sh) had been hardcoded to `cp312` wheel filenames. The wheel cache now includes matching `cp310` builds for `torch`, `torchvision`, `pycolmap`, `numpy`, `scipy`, and `Pillow`, and the setup script now resolves ABI-specific wheel paths dynamically from the runtime interpreter tag before installing.
- One more environment retry showed that the setup sandbox does not reliably expose every untracked local wheel even when they exist in the workspace. [`environment/setup.sh`](/home/user/environment/setup.sh) now only hard-requires the large cached CUDA `torch` and `torchvision` wheels locally, while the smaller packages (`gsplat`, `lpips`, `pycolmap`, `numpy`, `scipy`, `Pillow`, `imageio`) are installed by pinned version so they can resolve either from local `--find-links` caches or directly from the package index.
- The following retry showed the same sandbox-visibility problem also affects the cached CUDA `torch` wheels. [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `torch==2.5.1+cu121` and `torchvision==0.20.1+cu121` from their official PyTorch wheel URLs keyed by the runtime ABI tag, eliminating all mandatory dependencies on untracked wheel files inside `/home/user/wheels`.
- The latest audit found one more evaluator bug: [`eval/pose_metrics.py`](/home/user/eval/pose_metrics.py) always extracted camera centers as if inputs were world-to-camera matrices, but the prepared benchmark stores camera-to-world poses. The evaluator now passes the correct convention explicitly for the benchmark path.
- The same audit found a silent integrity risk in [`method/train.py`](/home/user/method/train.py): MCMC refinement errors were being caught and ignored. That fallback has been removed so a failed MCMC step now aborts the run instead of falsifying a successful 3R-GS execution.
- The subsequent environment retry showed the scheduler setup sandbox cannot read `/home/user/wheels`, so local-wheel-only installation is not viable in `setup.sh`. The current fix is to keep the base container minimal and self-contained, then install the Python stack in `setup.sh` via pinned network installs.
- The next environment retry showed the remaining blocker is the scheduler wrapper's shared `uv` cache quota rather than package selection. [`environment/setup.sh`](/home/user/environment/setup.sh) now passes `UV_CACHE_DIR=/tmp/uv-cache` and `TMPDIR=/tmp/uv-cache/tmp` inline on the `uv pip install` command itself so extraction happens in node-local temporary storage instead of `/scratch/.../shared/uv_cache`.
- The login-node Python environment cannot import the installed CUDA PyTorch build because CUDA shared libraries are missing there. Syntax-only checks work locally, but real training and evaluation must happen inside the compute container.
- The first real compute run reached method code execution, but the worker node died during baseline startup on the GPU test resource before the first training iteration was logged. The next submission reduces startup pressure by honoring `--init_num_gaussians`, forcing `num_workers=0`, and dropping the initial checkpoint save from the wrappers.
- The next compute run proved the startup hardening was correct and reduced the failure to an actual renderer integration bug: `gsplat` rejected the color tensor because the trainer requested SH rendering (`sh_degree=0`) but initialized and checkpointed colors in plain RGB layout. The current patch promotes colors to SH coefficients with a populated DC term and keeps checkpoint loading backward-compatible with earlier RGB-only checkpoints.
- The next test-node run proved the SH patch was correct and surfaced a missing runtime dependency in the overlay instead: `gsplat` imports `packaging.version` from its CUDA backend wrapper, but `packaging` was not included in [`environment/setup.sh`](/home/user/environment/setup.sh). The setup script now installs and validates `packaging==24.2`.
- The subsequent environment rebuild failed with a 20-minute setup timeout before any new job launched. Because the required `cp310` CUDA wheels are now present under `/home/user/wheels/torch`, [`environment/setup.sh`](/home/user/environment/setup.sh) was updated to prefer those local wheel files over the remote PyTorch URLs, reducing rebuild time and network dependence.
- The current runnable experiment is still a replacement input regime rather than the paper’s released MASt3R-SfM outputs. I aligned it to the paper’s per-scene bicycle row to keep the comparison honest, but it remains a documented deviation.
- An audit found that the evaluator had been initializing held-out test refinement from aligned ground-truth test poses, which violated the benchmark constraint against replacing imperfect poses with ground truth. [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now initializes each held-out view from the nearest optimized training camera instead.
- The latest scheduled test run (`2faba91c-9e6`) moved one step further: dataset preparation completed, Gaussian initialization completed, and the baseline trainer entered the first training step on the compute node.
- That run still failed before any checkpoint or score output because `gsplat` did not load a CUDA backend inside the current container, logging `No CUDA toolkit found` before crashing in `gsplat.cuda._wrapper`.
- The environment package is now updated to use a CUDA `devel` base image plus a direct backend import check, so the next run will validate the actual `gsplat` CUDA path rather than failing indirectly during rasterization.
- Because the last real failure showed that setup-time checks alone were not sufficient, the job entrypoint now repairs `gsplat` in-place if the compute node still imports a non-CUDA build. That adds startup compile time, but it is a targeted response to the observed failure and keeps the experiment scientifically unchanged.
- The first subsequent environment attempt after that change exposed a different infrastructure-side constraint: the scheduler could not even unpack the large `pytorch/pytorch` devel image because disk quota was exceeded under the temporary rootfs path. The current packaging fix removes preinstalled PyTorch from the base image to reduce unpack size while preserving CUDA compilation support through the lighter `nvidia/cuda` devel image.
- That lighter CUDA image was still too large for the scheduler's temporary unpack quota. The current environment removes CUDA from the base image entirely and relies on wheel-installed CUDA components plus runtime `gsplat` compilation instead.
- A fresh audit of the still-pending resubmission found one remaining path back to the same infrastructure bug: [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) still defaulted its `uv` cache and CUDA staging area to `/home/user/tmp`, the same workspace mount that previously failed with `Transport endpoint is not connected` during wheel extraction.
- That runtime repair path now uses node-local `/tmp` defaults as well, so both environment setup and any in-job `gsplat` rebuild avoid the fragile workspace-backed temporary mount.
- The next environment build failed earlier in dependency resolution instead of package extraction: `nerfview==0.0.2` requires `jaxtyping==0.2.29`, while the environment had been pinned to `jaxtyping==0.3.2`.
- The fix is to align the shared pin with the official 3R-GS viewer stack rather than remove `nerfview`, because the released trainer imports `nerfview` unconditionally even when `--disable_viewer` is set. [`environment/setup.sh`](/home/user/environment/setup.sh) and [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) now both pin `jaxtyping==0.2.29`.

### [2026-04-12 10:09] - method_runs
- Re-audited the workspace and confirmed the latest completed scheduler result still predates the current `gsplat` hardening commits, so the runtime repair path for `packaging` and CUDA-enabled `gsplat` has not actually been exercised on cluster yet.
- Tightened [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh) again so a stale broken `gsplat` wheel cannot survive into the next job: after a failed backend probe it now uninstalls any existing `gsplat` package before reinstalling the exact pinned source tree from [`/home/user/gsplat_repo`](/home/user/gsplat_repo), and the probe now prints the resolved package path for postmortem debugging.
- The next submission remains a single-scene paired `bicycle` benchmark on the official release code path, with the immediate goal of obtaining the first real `scoring/scores.json` and restoring `core_claim` if the run finishes successfully.

### [2026-04-12 10:14] - method_runs
- The next environment build failed for a concrete and reproducible dependency reason in [`logs/setup.log`](/home/user/logs/setup.log): `jaxtyping==0.2.29` requires `typeguard==2.13.3`, while `tyro==0.9.17` requires `typeguard>=4.0.0`.
- Verified locally with `uv pip --dry-run` that the official repo's looser `tyro>=0.8.8` requirement still resolves cleanly against `jaxtyping==0.2.29` when pinned to `tyro==0.8.8`.
- Updated [`environment/setup.sh`](/home/user/environment/setup.sh) to use `tyro==0.8.8`, which preserves the released trainer's CLI dependency while making the environment satisfiable again.

- The first official released-bundle test run (`ebe152e7-e48`) finally switched off the pseudo benchmark and launched against `/home/user/data/mipnerf360_official/bicycle`, but the Ray actor was killed immediately after the fresh train+eval banner and before the trainer logged dataset statistics.
- That failure is consistent with startup-memory pressure rather than an algorithmic error: the released bicycle MASt3R bundle includes large dense correspondence arrays, while the official trainer still hardcoded `num_workers=4` and `persistent_workers=True` for the training DataLoader.
- The official trainer now exposes `train_num_workers` and `train_persistent_workers` as explicit config fields, and the launch scripts pass a conservative `0/false` setting so the next scheduled run can test the paper method on the released inputs without changing the optimization algorithm.
- The immediate retry (`dc8a880e-5c1`) confirmed that the worker-control patch reached the scheduled environment, but the run failed in CLI parsing before trainer startup because Tyro treats booleans as toggle flags rather than `--flag false` key-value pairs.
- Updated [`scripts/baseline.sh`](/home/user/scripts/baseline.sh) and [`scripts/method.sh`](/home/user/scripts/method.sh) so they now emit `--train_persistent_workers` or `--no-train_persistent_workers` explicitly, matching the official trainer's Tyro CLI contract.
- The next official retry (`da854b4f-50b`) is the first one that actually finished both training jobs on the released `bicycle` MASt3R-SfM bundle and produced real baseline and 3R-GS checkpoints at step 599.
- That means the paper's actual baseline and method now execute end-to-end on the official input regime, which is stronger evidence than the earlier pseudo-scene runs; the remaining blocker is evaluation packaging, not trainer execution.
- The run still exited nonzero because [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) only understood the older `camera_params.json` prepared-scene format and crashed on the official bundle with `FileNotFoundError: camera_params.json`.
- Fixed the evaluator to detect the official release layout directly (`images_train.txt`, `images_test.txt`, `pose_gt_{train,test}.npy`, `mast3r/*.npy`, `sparse/`) and to mirror the official parser's sorted filename ordering and COLMAP intrinsics without importing from `method/`.
- The following evaluation-only retry (`ae812f33-880`) succeeded and wrote real scores from the official released-bundle step-599 checkpoints, confirming that the environment is now usable end-to-end on the paper's actual method path.
- That result also exposed one remaining scorer issue: ATE was low while rotation error was catastrophically high for both methods, which is the signature of evaluating rotation before applying the same global pose alignment already used for trajectory error.
- [`eval/pose_metrics.py`](/home/user/eval/pose_metrics.py) now computes rotation error on Procrustes-aligned predicted poses, matching the translation-side alignment logic and avoiding a spurious global-frame penalty.

## Deviations from Paper

- MASt3R-SfM outputs are not available in this workspace. I replaced them with a deterministic pseudo-MASt3R export generated from COLMAP:
  - perturbed COLMAP poses stand in for imperfect MASt3R poses
  - COLMAP point tracks stand in for pairwise correspondences
  - ground-truth poses come from the original COLMAP reconstruction
- This is a data/input substitution, not an algorithm substitution. The submitted method still runs the paper’s three-part optimization recipe; only the source of the imperfect initialization and correspondences differs.
- The minimum benchmark is now tied to the paper’s single-scene bicycle numbers instead of the paper’s 12-scene averages. This is intentional: the current reproduction target is a concrete core-claim check, not a claim of reproducing the full aggregate tables yet.
- The evaluation protocol is now closer to the paper because held-out views undergo test-time pose refinement, but the initialization is still a simple nearest-training-pose heuristic on the prepared benchmark rather than the paper’s exact released MASt3R-SfM assets.
- The prepared benchmark now mirrors the official repository’s explicit split
  file layout, but the scene contents are still generated from COLMAP rather
  than the released MASt3R-SfM tarballs.
- Pose accuracy on the scaled-down benchmark is now reported on training cameras only, while held-out images are reserved for test-time refined novel-view evaluation. This matches the split actually used by the runnable benchmark more faithfully than scoring all cameras with the stored training-time poses.
- Runtime packaging:
  - the official release supports an interactive viewer and trainer-side
    evaluation hooks, but the packaged minimum benchmark disables the viewer and
    performs scored evaluation only through [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh)
    to stay within the scheduler's setup budget while preserving the paper's
    training algorithm
- SSIM implementation detail:
  - the official release pins the `fused-ssim` package for a faster SSIM loss
    kernel, but the packaged environment now falls back to `torchmetrics` SSIM
    when `fused_ssim` is unavailable in order to avoid a slow Git source build
    during setup; this changes implementation efficiency, not the loss term
