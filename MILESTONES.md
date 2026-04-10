# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-11 00:xx] - core_claim (in progress)
- Job 374dd814-ca9 FAILED: ImportError - train.py imported `build_correspondence_graph` from `epipolar_loss` but it's in `data_utils`. Fixed imports.
- Job 1ac3f294-f8c FAILED: FileNotFoundError - `load_colmap_cameras` looked for binary at `sparse_dir/sparse/0` but Mip-NeRF360 data IS at `sparse_dir` (which IS sparse/0). Fixed: check `sparse_dir/cameras.bin` directly.
- Re-submitted GPU job with both fixes

### [2026-04-10 18:xx] - core_claim (from prior iterations)
- Fixed critical bugs in `method/train.py`:
  1. **MCMC optimizer desync (CRITICAL)**: After MCMC `sample_add` densification, gsplat creates NEW `nn.Parameter` objects. Fix: sync class attributes and rebuild optimizers after MCMC step.
  2. **Off-by-one MCMC boundaries**: Changed `>=`/`<=` to `>`/`<` for MCMC boundary checks.
  3. **Missing quaternion optimizer**: Added quaternions to Gaussian optimizer.
- `environment/container.def`: CUDA image needs python3 python3-pip python3-dev via apt-get.
- Full 3R-GS implementation: data_utils, pose_refiner, epipolar_loss, train.py
- eval/: metrics.py, pose_metrics.py, evaluate_scene.py
- All scripts: evaluate.sh, download.sh, reproduce.sh, method.sh, baseline.sh, run.sh
- Paper analysis and briefing files complete
- Deviation: Using COLMAP poses (not MASt3R-SfM)
