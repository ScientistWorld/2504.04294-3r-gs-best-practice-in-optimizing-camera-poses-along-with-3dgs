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
  - train/test split in the dataset now matches the intended fractional range
  - binary COLMAP loading now exports 3D points for initialization
- Because released MASt3R outputs are not present in the workspace, I added a deterministic preparation step that converts a COLMAP scene into a pseudo-MASt3R input bundle while preserving the paper algorithm:
  - [`data/prepare_pseudo_mast3r.py`](/home/user/data/prepare_pseudo_mast3r.py)
  - exported scene: `/home/user/data/3rgs_prepared/bicycle_factor4_seed0`
- Evaluation now has a real scene-level entry point that writes the required score schema:
  - [`eval/run_scene_eval.py`](/home/user/eval/run_scene_eval.py)
  - [`scripts/evaluate.sh`](/home/user/scripts/evaluate.sh)
- The job entrypoint now runs a paired experiment:
  - baseline direct-pose training
  - 3R-GS training
  - evaluation into `scoring/scores.json`

## Results Achieved

- No completed paired training result yet in `scoring/scores.json`.
- Prepared-scene export for `bicycle` completed successfully:
  - 194 images
  - 4,128 correspondence edges
  - perturbed initial poses plus ground-truth pose arrays

## What Remains

- Run the paired baseline-vs-3R-GS job and inspect whether the method improves PSNR and pose error on the prepared `bicycle` scene.
- If the run completes cleanly, compare reproduced metrics against the paper’s direction of improvement and decide whether the evidence is strong enough for `core_claim`.
- Fill wrap-up scoring documents (`TARGETS.md`, `CONSTRAINTS.md`, `DIRECTION.md`, `EXPERIMENTS.md`) after at least one credible scored result exists.

## Issues Encountered

- The original workspace scripts were not scientifically usable as submitted:
  - baseline and method wrappers used nonexistent CLI flags
  - `scripts/evaluate.sh` wrote placeholder JSON instead of real scores
  - `scripts/run.sh` disabled epipolar loss and used ad hoc inline evaluation
- The login-node Python environment cannot import the installed CUDA PyTorch build because CUDA shared libraries are missing there. Syntax-only checks work locally, but real training and evaluation must happen inside the compute container.

## Deviations from Paper

- MASt3R-SfM outputs are not available in this workspace. I replaced them with a deterministic pseudo-MASt3R export generated from COLMAP:
  - perturbed COLMAP poses stand in for imperfect MASt3R poses
  - COLMAP point tracks stand in for pairwise correspondences
  - ground-truth poses come from the original COLMAP reconstruction
- This is a data/input substitution, not an algorithm substitution. The submitted method still runs the paper’s three-part optimization recipe; only the source of the imperfect initialization and correspondences differs.
