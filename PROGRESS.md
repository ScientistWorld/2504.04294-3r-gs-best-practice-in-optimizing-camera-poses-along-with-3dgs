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
- The epipolar loss now matches the intended symmetric geometry more closely:
  - symmetric distances are evaluated on the correct opposite-image points
  - match confidences act as direct multipliers instead of being renormalized away
- The job entrypoint now runs a paired experiment:
  - baseline direct-pose training
  - 3R-GS training
  - evaluation into `scoring/scores.json`
- The scoring package is now benchmark-ready for the minimum scene-level claim:
  - reference now includes a paper-grounded `mipnerf360_bicycle_core` experiment
  - scoring docs are filled for the bicycle core benchmark
  - environment packaging now follows the intended split between `container.def` and `setup.sh`

## Results Achieved

- No completed paired training result yet in `scoring/scores.json`.
- `python validate.py` now only fails because `scoring/scores.json` is still empty; the reference schema itself validates.
- Scheduler audit showed why the previous turn still lacked evidence:
  - one earlier GPU test job failed on a stale `build_correspondence_graph` import mismatch
  - the next job still executed the obsolete raw-COLMAP path and crashed before checkpointing because `images.txt` was not present
- The current checked-in scripts no longer use those broken paths; the next submission is the first one aligned with the repaired prepared-scene benchmark.
- Prepared-scene export for `bicycle` completed successfully:
  - 194 images
  - 4,128 correspondence edges
  - perturbed initial poses plus ground-truth pose arrays

## What Remains

- Run the paired baseline-vs-3R-GS job and inspect whether the method improves PSNR and pose error on the prepared `bicycle` scene.
- Convert the now-audited runnable pipeline into actual evidence by completing one scheduled end-to-end paired run that writes `scoring/scores.json`.
- If the run completes cleanly, compare reproduced metrics against the paper’s direction of improvement and decide whether the evidence is strong enough for `core_claim`.
- Confirm the updated packaging works on a real scheduled run after the environment-script changes.

## Issues Encountered

- The original workspace scripts were not scientifically usable as submitted:
  - baseline and method wrappers used nonexistent CLI flags
  - `scripts/evaluate.sh` wrote placeholder JSON instead of real scores
  - `scripts/run.sh` disabled epipolar loss and used ad hoc inline evaluation
- One environment build failed before job submission because `uv` was pointed at a shared cache directory that hit disk quota on the cluster side. The setup script now redirects `UV_CACHE_DIR` to `/tmp/uv-cache` and removes it after installation so the build does not depend on shared cache capacity.
- The login-node Python environment cannot import the installed CUDA PyTorch build because CUDA shared libraries are missing there. Syntax-only checks work locally, but real training and evaluation must happen inside the compute container.
- The current runnable experiment is still a replacement input regime rather than the paper’s released MASt3R-SfM outputs. I aligned it to the paper’s per-scene bicycle row to keep the comparison honest, but it remains a documented deviation.

## Deviations from Paper

- MASt3R-SfM outputs are not available in this workspace. I replaced them with a deterministic pseudo-MASt3R export generated from COLMAP:
  - perturbed COLMAP poses stand in for imperfect MASt3R poses
  - COLMAP point tracks stand in for pairwise correspondences
  - ground-truth poses come from the original COLMAP reconstruction
- This is a data/input substitution, not an algorithm substitution. The submitted method still runs the paper’s three-part optimization recipe; only the source of the imperfect initialization and correspondences differs.
- The minimum benchmark is now tied to the paper’s single-scene bicycle numbers instead of the paper’s 12-scene averages. This is intentional: the current reproduction target is a concrete core-claim check, not a claim of reproducing the full aggregate tables yet.
