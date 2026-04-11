# Progress

## What Works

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
- Dataset acquisition now follows the shared-data requirement more closely:
  - [`scripts/download.sh`](/home/user/scripts/download.sh) now stages Mip-NeRF360 under `/home/user/shared/datasets/mipnerf360`
  - the same script also writes a reusable download recipe at `/home/user/shared/datasets/mipnerf360/download_mipnerf360.sh`

## Results Achieved

- No completed paired training result yet in `scoring/scores.json`.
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
- Confirm the new PyTorch-runtime base image plus lightweight `setup.sh` actually builds on the scheduler and reaches job submission.

## Issues Encountered

- The original workspace scripts were not scientifically usable as submitted:
  - baseline and method wrappers used nonexistent CLI flags
  - `scripts/evaluate.sh` wrote placeholder JSON instead of real scores
  - `scripts/run.sh` disabled epipolar loss and used ad hoc inline evaluation
- One environment build failed before job submission because `uv` was pointed at a shared cache directory that hit disk quota on the cluster side. The setup script now redirects `UV_CACHE_DIR` to `/tmp/uv-cache` and removes it after installation so the build does not depend on shared cache capacity.
- A later environment attempt timed out during `setup.sh` after 20 minutes. The setup path now installs the heaviest packages (`torch`, `torchvision`, `gsplat`, `pycolmap`, `lpips`, `numpy`, `scipy`, `Pillow`, `imageio`) from the existing local wheel caches first and drops the unnecessary `scikit-image` dependency to shorten environment setup.
- The next environment retry exposed the real remaining packaging bug: the container uses Python 3.10, while [`environment/setup.sh`](/home/user/environment/setup.sh) had been hardcoded to `cp312` wheel filenames. The wheel cache now includes matching `cp310` builds for `torch`, `torchvision`, `pycolmap`, `numpy`, `scipy`, and `Pillow`, and the setup script now resolves ABI-specific wheel paths dynamically from the runtime interpreter tag before installing.
- One more environment retry showed that the setup sandbox does not reliably expose every untracked local wheel even when they exist in the workspace. [`environment/setup.sh`](/home/user/environment/setup.sh) now only hard-requires the large cached CUDA `torch` and `torchvision` wheels locally, while the smaller packages (`gsplat`, `lpips`, `pycolmap`, `numpy`, `scipy`, `Pillow`, `imageio`) are installed by pinned version so they can resolve either from local `--find-links` caches or directly from the package index.
- The following retry showed the same sandbox-visibility problem also affects the cached CUDA `torch` wheels. [`environment/setup.sh`](/home/user/environment/setup.sh) now installs `torch==2.5.1+cu121` and `torchvision==0.20.1+cu121` from their official PyTorch wheel URLs keyed by the runtime ABI tag, eliminating all mandatory dependencies on untracked wheel files inside `/home/user/wheels`.
- The latest audit found one more evaluator bug: [`eval/pose_metrics.py`](/home/user/eval/pose_metrics.py) always extracted camera centers as if inputs were world-to-camera matrices, but the prepared benchmark stores camera-to-world poses. The evaluator now passes the correct convention explicitly for the benchmark path.
- The same audit found a silent integrity risk in [`method/train.py`](/home/user/method/train.py): MCMC refinement errors were being caught and ignored. That fallback has been removed so a failed MCMC step now aborts the run instead of falsifying a successful 3R-GS execution.
- The subsequent environment retry showed the scheduler setup sandbox cannot read `/home/user/wheels`, so local-wheel-only installation is not viable in `setup.sh`. The current fix is to move PyTorch into the base container and keep `setup.sh` limited to smaller network installs.
- The next environment retry showed the remaining blocker is the scheduler wrapper's shared `uv` cache quota rather than package selection. [`environment/setup.sh`](/home/user/environment/setup.sh) now passes `UV_CACHE_DIR=/tmp/uv-cache` and `TMPDIR=/tmp/uv-cache/tmp` inline on the `uv pip install` command itself so extraction happens in node-local temporary storage instead of `/scratch/.../shared/uv_cache`.
- The login-node Python environment cannot import the installed CUDA PyTorch build because CUDA shared libraries are missing there. Syntax-only checks work locally, but real training and evaluation must happen inside the compute container.
- The first real compute run reached method code execution, but the worker node died during baseline startup on the GPU test resource before the first training iteration was logged. The next submission reduces startup pressure by honoring `--init_num_gaussians`, forcing `num_workers=0`, and dropping the initial checkpoint save from the wrappers.
- The next compute run proved the startup hardening was correct and reduced the failure to an actual renderer integration bug: `gsplat` rejected the color tensor because the trainer requested SH rendering (`sh_degree=0`) but initialized and checkpointed colors in plain RGB layout. The current patch promotes colors to SH coefficients with a populated DC term and keeps checkpoint loading backward-compatible with earlier RGB-only checkpoints.
- The next test-node run proved the SH patch was correct and surfaced a missing runtime dependency in the overlay instead: `gsplat` imports `packaging.version` from its CUDA backend wrapper, but `packaging` was not included in [`environment/setup.sh`](/home/user/environment/setup.sh). The setup script now installs and validates `packaging==24.2`.
- The subsequent environment rebuild failed with a 20-minute setup timeout before any new job launched. Because the required `cp310` CUDA wheels are now present under `/home/user/wheels/torch`, [`environment/setup.sh`](/home/user/environment/setup.sh) was updated to prefer those local wheel files over the remote PyTorch URLs, reducing rebuild time and network dependence.
- The current runnable experiment is still a replacement input regime rather than the paper’s released MASt3R-SfM outputs. I aligned it to the paper’s per-scene bicycle row to keep the comparison honest, but it remains a documented deviation.
- An audit found that the evaluator had been initializing held-out test refinement from aligned ground-truth test poses, which violated the benchmark constraint against replacing imperfect poses with ground truth. [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py) now initializes each held-out view from the nearest optimized training camera instead.

## Deviations from Paper

- MASt3R-SfM outputs are not available in this workspace. I replaced them with a deterministic pseudo-MASt3R export generated from COLMAP:
  - perturbed COLMAP poses stand in for imperfect MASt3R poses
  - COLMAP point tracks stand in for pairwise correspondences
  - ground-truth poses come from the original COLMAP reconstruction
- This is a data/input substitution, not an algorithm substitution. The submitted method still runs the paper’s three-part optimization recipe; only the source of the imperfect initialization and correspondences differs.
- The minimum benchmark is now tied to the paper’s single-scene bicycle numbers instead of the paper’s 12-scene averages. This is intentional: the current reproduction target is a concrete core-claim check, not a claim of reproducing the full aggregate tables yet.
- The evaluation protocol is now closer to the paper because held-out views undergo test-time pose refinement, but the initialization is still a simple nearest-training-pose heuristic on the prepared benchmark rather than the paper’s exact released MASt3R-SfM assets.
- Pose accuracy on the scaled-down benchmark is now reported on training cameras only, while held-out images are reserved for test-time refined novel-view evaluation. This matches the split actually used by the runnable benchmark more faithfully than scoring all cameras with the stored training-time poses.
