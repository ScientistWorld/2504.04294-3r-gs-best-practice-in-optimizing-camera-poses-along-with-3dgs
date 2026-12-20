# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-13 09:56] - core_claim
- Ran the official 3R-GS code path on the released Mip-NeRF360 bicycle MASt3R-SfM bundle.
- Scored a matched baseline checkpoint and a full 3R-GS checkpoint through the method-independent evaluator.
- 3R-GS improved over the matched baseline on PSNR/SSIM and pose quality in `scoring/scores.json`.

### [2026-04-23 19:52] - core_claim
- Re-ran the slice-based evaluator on the same official checkpoints and validated the train/test score artifacts.
- Confirmed the reusable environment passes `python3 validate.py --compare`.

### [2026-05-15 00:00] - core_claim
- Recovered the train/test evaluator artifacts after a silent GPU refresh returned without logs or a return code.
- Added a CPU-only merge path, refreshed the canonical score artifact, and left split score files to be produced by the runner scripts.

### [2026-05-22 11:53] - core_claim
- Final verification confirmed the method/eval separation, scoring structure, train/test artifacts, and download URLs.
- Moved ignored local data payloads under `data/downloads/` and refreshed path documentation.
- Re-ran `python validate.py --compare`; all checks passed.

### [2026-05-22 11:57] - core_claim
- Revalidated the existing final package with `python3 validate.py --compare`.
- Confirmed the checked-in `scoring/scores.json` still supports the single-scene core claim and the reusable evaluator remains structurally valid.

### [2026-05-22 12:02] - core_claim
- Final verification kept the milestone at `core_claim`.
- Generalized the strict problem definition to remove solution-side tool names.
- Fixed downloader symlink refresh behavior and re-ran `python3 validate.py --compare`; all checks passed.

### [2026-12-20] - core_claim (hardening)
- Restored the paper's settings (images_4, 30k iterations, one GPU, MCMC cap 1M) for 3R-GS and the 3DGS + MASt3R-SfM baseline.
- Hidden test (12 held-out views, 147 cameras): 3R-GS 24.41 dB / 0.714 / 0.251, 0.063 deg, ATE 0.0101 vs baseline 16.95 / 0.284 / 0.572, 1.06 deg (paper: 24.89 / 0.727 / 0.252, 0.09 deg vs 17.52 / 0.303 / 0.567, 1.07 deg).
- Rebuilt the evaluator (export-based, paper test-time refinement, worst values on failure), moved all answers to eval/, closed the red-team shortcuts; details and before/after in HARDENING.md.

## Stop Justification
- Completed at milestone `core_claim`.
