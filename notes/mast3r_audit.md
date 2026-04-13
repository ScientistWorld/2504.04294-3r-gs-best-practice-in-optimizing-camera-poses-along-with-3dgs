# MASt3R Path Audit

Current state:
- The workspace consumes MASt3R-style bundles, but `data/prepare_pseudo_mast3r.py` fabricates them from COLMAP.
- No local code path runs real MASt3R inference on a scene yet.

Fastest faithful next step:
1. Stage upstream MASt3R + DUSt3R dependencies and the `MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric` checkpoint.
2. Run the upstream scene-reconstruction path (`mast3r/demo.py` -> `make_pairs(...)` -> `sparse_global_alignment(...)`) on one scene.
3. Export the resulting poses/point cloud into the bundle contract already consumed by:
   - `method/data_utils.py`
   - `method/official_3rgs/src/datasets/mast3r.py`

Missing assets in this workspace:
- No MASt3R/DUSt3R checkpoint in `/home/user/shared/models`
- No integrated MASt3R inference script in `scripts/` or `method/`

Important files:
- `data/prepare_pseudo_mast3r.py`
- `method/data_utils.py`
- `method/train.py`
- `method/official_3rgs/src/datasets/mast3r.py`
- `method/official_3rgs/README.md`
- `/home/user/tmp/mast3r_upstream/mast3r/demo.py`
- `/home/user/tmp/mast3r_upstream/mast3r/cloud_opt/sparse_ga.py`
