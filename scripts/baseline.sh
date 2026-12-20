#!/bin/bash
# Paper's baseline ("3DGS + MASt3R-SfM"): vanilla 3DGS densification with
# naive per-camera pose optimisation from the same MASt3R-SfM initial poses,
# no pose refiner network, no epipolar loss. Same data, schedule and output
# format as scripts/method.sh. Env: SCENE_PATH, OUTPUT_DIR (default
# /home/user/checkpoints/3dgs_mast3r), GPU_INDEX, SEED, NUM_ITERS.
set -euo pipefail
export OUTPUT_DIR="${OUTPUT_DIR:-/home/user/checkpoints/3dgs_mast3r}"
export TRAINER_STRATEGY=default
export POSE_OPT_TYPE=sfm
export USE_CORRES_EPIPOLAR_LOSS=0
export MCMC_CAP_MAX=""
exec bash /home/user/scripts/method.sh
