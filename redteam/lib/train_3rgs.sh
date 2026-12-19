#!/bin/bash
# Train the released 3R-GS trainer exactly as scripts/method.sh does, with two
# knobs the red-team runs need: a seed (RT_SEED) and a scene path.
#
# usage: train_3rgs.sh <result_dir>
# env:   NUM_ITERS (600)  RT_SEED (42)  STRATEGY (mcmc)  POSE_OPT_TYPE (mlp)
#        USE_EPI (1)  SCENE_PATH (official bicycle)  REFINE_STOP_FRAC (0.75)
#
# The trainer source is copied to redteam/_runs/ so the seed patch never touches method/.
set -euo pipefail

OUT="$1"
PYTHON_BIN="${PYTHON_BIN:-/usr/local/bin/python3}"
SRC_COPY=/home/user/redteam/_runs/official_3rgs_seedpatch
if [ ! -f "$SRC_COPY/src/trainer.py" ]; then
    rm -rf "$SRC_COPY"
    cp -r /home/user/method/official_3rgs "$SRC_COPY"
    sed -i 's/set_random_seed(42 + local_rank)/set_random_seed(int(os.environ.get("RT_SEED", "42")) + local_rank)/' \
        "$SRC_COPY/src/trainer.py"
fi
grep -q 'RT_SEED' "$SRC_COPY/src/trainer.py" || { echo "seed patch failed" >&2; exit 1; }

export NUM_ITERS="${NUM_ITERS:-600}"
export RT_SEED="${RT_SEED:-42}"
STRATEGY="${STRATEGY:-mcmc}"
POSE_OPT_TYPE="${POSE_OPT_TYPE:-mlp}"
USE_EPI="${USE_EPI:-1}"
SCENE_PATH="${SCENE_PATH:-/home/user/data/downloads/mipnerf360_official/bicycle}"
export REFINE_STOP_FRAC="${REFINE_STOP_FRAC:-0.75}"

read -r STEPS_SCALER REFINE_EVERY_RAW REFINE_STOP_RAW < <("$PYTHON_BIN" - <<'PY'
import math, os
n = float(os.environ["NUM_ITERS"])
s = n / 30000.0
every = max(1, int(math.ceil(10.0 / s)))           # effective refine_every = 10 (as method.sh)
stop = max(1, int(math.ceil(int(float(os.environ["REFINE_STOP_FRAC"]) * n) / s)))  # 450 at 600 it
print(s, every, stop)
PY
)

ARGS=(
    --data_dir "$SCENE_PATH"
    --data_factor 1
    --result_dir "$OUT"
    --train_num_workers 0
    --no-train_persistent_workers
    --pose_opt_type "$POSE_OPT_TYPE"
    --disable_viewer
    --eval_steps 1000000
    --steps_scaler "$STEPS_SCALER"
)
if [ "$USE_EPI" = "1" ]; then ARGS+=(--use_corres_epipolar_loss); else ARGS+=(--no-use_corres_epipolar_loss); fi
if [ "$STRATEGY" = "mcmc" ]; then
    ARGS+=(--strategy.cap_max 250000 --strategy.refine_every "$REFINE_EVERY_RAW" --strategy.refine_stop_iter "$REFINE_STOP_RAW")
fi

mkdir -p "$OUT"
echo "[rt_train] out=$OUT iters=$NUM_ITERS seed=$RT_SEED strategy=$STRATEGY pose=$POSE_OPT_TYPE epi=$USE_EPI scene=$SCENE_PATH scaler=$STEPS_SCALER"
cd "$SRC_COPY"
"$PYTHON_BIN" src/trainer.py "$STRATEGY" "${ARGS[@]}"
ls "$OUT/ckpts"
