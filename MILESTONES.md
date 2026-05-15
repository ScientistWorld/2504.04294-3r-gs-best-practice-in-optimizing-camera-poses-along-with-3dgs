# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13 09:56] - core_claim
- Ran the official 3R-GS code path on the released Mip-NeRF360 bicycle MASt3R-SfM bundle.
- Scored a matched baseline checkpoint and a full 3R-GS checkpoint through the method-independent evaluator.
- 3R-GS improved over the matched baseline on rendering quality and pose quality in `scoring/scores.json`.

### [2026-04-23 19:52] - core_claim
- Re-ran the slice-based evaluator on the same official checkpoints and validated the train/test score artifacts.
- Confirmed the reusable environment passes `python3 validate.py --compare`.

### [2026-05-15 00:00] - core_claim
- Recovered the train/test evaluator artifacts after a silent GPU refresh returned without logs or a return code.
- Added a CPU-only merge path, refreshed the canonical score artifact, and left split score files to be produced by the runner scripts.

## Stop Justification
- Completed at milestone `core_claim`: the official 3R-GS code path was run and
  scored against a matched 3DGS baseline on the released Mip-NeRF360 bicycle
  MASt3R-SfM bundle.
