# Verification Report

## Initial Assessment
The workspace started at a defensible `core_claim` milestone. The active
score artifact contains one reproduced benchmark, `mipnerf360_bicycle_core`,
where the paper method improves over the matched baseline on PSNR, SSIM,
rotation error, ATE, max rotation error, and max ATE. LPIPS is slightly worse,
and the absolute rendering quality is well below the paper's full-run number,
so higher milestones are not justified.

`python validate.py --compare` passed at the start of verification. The
method implementation uses the official 3R-GS code path, while `eval/` does
not import from `method/` and reads checkpoints plus pose artifacts.

## Issues Found
- Minor: some method-safe documentation still referenced an older local scene
  path outside `data/downloads/` instead of the portable
  `data/downloads/mipnerf360_official/bicycle` path used by `download.sh` and
  the runnable scripts on a fresh clone.
- Minor: large ignored local data directories existed directly under `data/`
  instead of under the single intended ignored payload directory,
  `data/downloads/`.
- Cosmetic: untracked Python `__pycache__` output existed under `eval/`.

No critical scoring or reproduction-integrity issue was found. The scored
metrics are scientific quantities rather than paper-deviation metrics, no
wall-clock-speed metric is scored, and the train/test evaluator scripts use
separate slice files while discovering method checkpoints rather than
hardcoding one method name.

## Fixes Applied
- Moved the local ignored data payloads into `data/downloads/` so the current
  workspace layout matches the fresh-clone download contract.
- Updated `scripts/download.sh` and `scripts/reproduce.sh` so the generated
  pseudo fallback scene also lives under `data/downloads/3rgs_prepared/`.
- Updated `briefing/evaluation.md`, `scoring/CONSTRAINTS.md`, and
  `PROGRESS.md` to use the portable `data/downloads/...` scene path.
- Removed the untracked `eval/__pycache__` directory.
- Re-ran `python validate.py --compare`; all checks passed.

## Final Judgment
This workspace is ready to serve as a `core_claim` research gym. Improve-mode
agents have a working official 3R-GS reproduction, baseline, checkpoints, and
scoring artifacts. From-scratch agents get method-agnostic problem and
evaluation files, a reusable artifact-based evaluator, and clear constraints
for competing on the same data and metric surface.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: only one official scene, `mipnerf360_bicycle_core`, is currently packaged and scored
