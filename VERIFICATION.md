> **Historical (written before the hardening iteration).** The evaluator, data layout, scripts and
> scores described below were replaced; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Verification Report

## Initial Assessment
The workspace started at a defensible `core_claim` milestone. The active score
artifact contains one reproduced benchmark, `mipnerf360_bicycle_core`, where the
paper method improves over the matched baseline on PSNR, SSIM, rotation error,
ATE, max rotation error, and max ATE. LPIPS is slightly worse at the shortened
checkpoint, and absolute rendering quality remains below the paper's full-run
numbers, so higher milestones are not justified.

`python3 validate.py --compare` passes. The implementation uses the official
3R-GS code path, while `eval/` is independent from `method/` and scores existing
checkpoints plus pose artifacts rather than regenerating the experiment inline.
The train/test score files use matching method keys, separate slice evaluators,
and artifact-based evaluation.

## Issues Found
- Minor: `briefing/problem.md`, a strict method-agnostic file, still named
  solution-side representation and pose-estimation tools. That leaked more of
  the paper's approach family than a from-scratch scientist should receive from
  the problem definition.
- Minor: `scripts/download.sh` only created raw-data symlinks when no path
  existed. In a workspace with stale ignored symlinks, rerunning the downloader
  could leave the official-scene layout pointing at obsolete local paths.
- Minor: LPIPS does not improve in the current shortened reproduction, even
  though PSNR, SSIM, and pose metrics support the central claim.

No critical scoring or reproduction-integrity issue was found. The scored
metrics are scientific quantities rather than paper-deviation metrics, no
wall-clock-speed metric is scored, the reference values match the paper's
reported bicycle row, and the download URLs were checked with `curl -I -L`.

## Fixes Applied
- Generalized `briefing/problem.md` so the strict problem definition describes
  the task and success criteria without naming the paper's specific tools or
  representation choices.
- Updated `scripts/download.sh` to refresh existing symlinks under
  `data/downloads/mipnerf360_official/<scene>/` when the raw assets are present,
  while preserving any real files already in place.
- Re-ran `bash scripts/download.sh bicycle` to refresh local ignored symlinks
  and confirmed the checked URLs return HTTP 200.
- Re-ran `python3 validate.py --compare`; all checks passed.

## Final Judgment
This workspace is ready to serve as a `core_claim` research gym. Improve-mode
agents have a working official 3R-GS reproduction, matched baseline,
checkpoints, and scoring artifacts. From-scratch agents get method-agnostic
problem and evaluation files, a reusable artifact-based evaluator, and clear
constraints for competing on the same data and metric surface.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: single-scene shortened reproduction; LPIPS has not yet matched
  the paper's improvement
