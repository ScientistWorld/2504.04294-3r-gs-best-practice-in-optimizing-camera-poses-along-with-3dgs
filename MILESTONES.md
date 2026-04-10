# Reproduction Milestones

**Current: core_claim**

## Progress Log
- **2026-04-10 (audit + fixes)**: Found and fixed two issues: (1) `data_utils.py`: `_build_K_from_params` fallback for non-standard camera models now uses `width//factor` and `height//factor` as cx/cy defaults (was using pre-computed `w, h` variables), (2) `train.py`: added dataset dimension validation. GPU job submitted for 3R-GS training on Mip-NeRF360 bicycle (5000 iterations, factor-4 images, COLMAP poses).

## Stop Justification
