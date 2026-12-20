> **Historical (written before the hardening iteration).** The evaluator, data layout, scripts and
> scores described below were replaced; see `HARDENING.md`, `briefing/evaluation.md` and `scoring/`.

# Current Status: Core Claim Reproduced

## Summary

The workspace is in a valid `core_claim` state. The official 3R-GS code path
has been run on the released Mip-NeRF360 bicycle MASt3R-SfM bundle and scored
against a matched 3DGS baseline with the method-independent evaluator.

## What's Complete

### Implementation
- `method/official_3rgs/src/trainer.py` is the active method path.
- `scripts/method.sh` launches the paper method with MCMC, the shared MLP pose
  refiner, and the correspondence epipolar loss.
- `scripts/baseline.sh` launches the matched naive 3DGS pose-optimization
  baseline.

### Evaluation
- `scripts/evaluate.sh` calls only code in `eval/`.
- `scoring/scores.json` contains the active `mipnerf360_bicycle_core`
  reproduction.
- `python3 validate.py --compare` passes.

### Data and Checkpoints
- The current local official bundle is staged at
  `/home/user/data/mipnerf360_official/bicycle`.
- `scripts/download.sh` can repopulate a portable fresh clone under
  `data/downloads/mipnerf360_official`.
- Existing official step-599 baseline and 3R-GS checkpoints are available under
  `checkpoints/`.

## Current Job

The latest GPU refresh returned without logs or a return code. The canonical
`scoring/scores.json` was refreshed from prior successful slice evaluator
outputs using `eval/merge_slice_scores.py`, preserving held-out NVS metrics and
train-pose constraint metrics. The split score JSON files are not checked in;
they are produced by `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`
when the runner executes those scripts.
