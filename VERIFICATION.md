# Verification Report

## Initial Assessment
The workspace started in a mostly working `core_claim` state. The score artifact
in [`scoring/scores.json`](/home/user/scoring/scores.json) was real, current,
and structurally valid, and `python3 validate.py --compare` confirmed the
single reproduced experiment `mipnerf360_bicycle_core`. The method path still
implemented the paper's actual algorithm. The main problems were gym-packaging
issues: method leakage in benchmark-facing markdown, a stale end-to-end script
check that still expected the older pseudo-scene layout, and unnecessary
artifacts living in the workspace root.

## Issues Found
- Critical: [`briefing/evaluation.md`](/home/user/briefing/evaluation.md)
  leaked the paper's method and still described the obsolete pseudo-scene path
  instead of the current official released bundle.
- Minor: [`scoring/DIRECTION.md`](/home/user/scoring/DIRECTION.md) described
  the paper's implementation recipe too specifically for a from-scratch gym.
- Minor: [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) still
  required `camera_params.json`, which would reject the current official scene
  bundle even though that is the packaged benchmark path.
- Minor: the workspace root contained nonessential artifacts (`3R-GS/`,
  `gsplat_repo/`, a wheel file, and a core dump) that did not belong in the
  root gym layout.

## Fixes Applied
- Rewrote [`briefing/evaluation.md`](/home/user/briefing/evaluation.md) to be
  method-agnostic and aligned it with the actual official-scene benchmark at
  `/home/user/data/mipnerf360_official/bicycle`.
- Tightened the gym-facing scoring docs:
  [`scoring/TARGETS.md`](/home/user/scoring/TARGETS.md),
  [`scoring/EXPERIMENTS.md`](/home/user/scoring/EXPERIMENTS.md), and
  [`scoring/DIRECTION.md`](/home/user/scoring/DIRECTION.md) now describe the
  problem, experiment intent, and allowed research space without disclosing the
  paper's module design or training recipe.
- Fixed [`scripts/reproduce.sh`](/home/user/scripts/reproduce.sh) so the
  end-to-end path accepts the official released bundle layout by checking for
  `mast3r/`, pose arrays, and split files instead of `camera_params.json`.
- Moved nonessential root artifacts into
  [`tmp/root_cleanup`](/home/user/tmp/root_cleanup) and relocated the `gsplat`
  source checkout to [`method/gsplat_repo`](/home/user/method/gsplat_repo).
  Updated [`scripts/ensure_gsplat_cuda.sh`](/home/user/scripts/ensure_gsplat_cuda.sh)
  to rebuild from the new path.

## Final Judgment
This workspace is ready to serve as a usable gym. Improve-mode agents have a
working official 3R-GS path plus a valid scored baseline, and from-scratch
agents now receive method-safe problem and evaluation documents. The scoring
setup is reasonable for the current single reproduced experiment: it rewards
better held-out rendering while preserving the paper's pose-accuracy constraint,
and the active score artifact is plausible and not indicative of fabrication.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: only one official scene (`mipnerf360_bicycle_core`) is currently packaged and scored
