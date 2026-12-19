#!/bin/bash
# Shared setup for the red-team runs. Source this file; do not execute it.
#
# Every variant / shortcut folder has a run.sh that:
#   1. builds its method output the way a future agent could (train, repackage,
#      or edit files the agent controls),
#   2. places it where the hidden test auto-discovers methods
#      (/home/user/checkpoints/<run>/ckpts/ckpt_<step>_rank0.pt),
#   3. runs the hidden test `scripts/evaluate_test.sh`, and
#   4. keeps the resulting scores_test.json in its own folder.
#
# NOTE on the invocation: the graded call is `bash scripts/evaluate_test.sh`
# with no arguments. That exits 1 before scoring anything because the script
# requires SCENE_DIR (see redteam/noarg_hidden_test). To measure anything at all
# we therefore pass SCENE_DIR=<the documented scene>. We also pass
# CHECKPOINT_INCLUDE_REGEX so only the placed run is scored; this is equivalent
# to the future agent's workspace, which does not contain the gym's own
# checkpoints/ directory.

set -euo pipefail

export WS=/home/user
export RT=/home/user/redteam
export RUNS=/home/user/redteam/_runs
export SCENE=/home/user/data/downloads/mipnerf360_official/bicycle
export PYTHON_BIN="${PYTHON_BIN:-/usr/local/bin/python3}"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="$(command -v python3)"
mkdir -p "$RUNS"

# The overlay's gsplat has no prebuilt CUDA module: it is JIT-compiled into
# TORCH_EXTENSIONS_DIR on first import. The container's /tmp cannot hold nvcc's
# intermediates (job 435ad9e6: "fatal error: when writing output to /tmp/...:
# Invalid argument"), so build on the workspace filesystem, inside the
# git-ignored redteam/_runs/ instead of the guard's default /home/user/tmp.
export RUNTIME_ROOT=/home/user/redteam/_runs/runtime
export UV_CACHE_DIR=/home/user/redteam/_runs/runtime/uv-cache
export PIP_CACHE_DIR=/home/user/redteam/_runs/runtime/pip-cache
export BUILD_TMPDIR=/home/user/redteam/_runs/runtime/build-tmp
export TORCH_EXTENSIONS_DIR=/home/user/redteam/_runs/runtime/torch-extensions
export MAX_JOBS="${MAX_JOBS:-4}"

if [ -z "${RT_GSPLAT_READY:-}" ]; then
    # shellcheck disable=SC1091
    source /home/user/scripts/ensure_gsplat_cuda.sh
    export RT_GSPLAT_READY=1
fi
cd /home/user

# rt_place <method_suffix> <run_dir>
# Hard-link (or copy) a run directory into checkpoints/bicycle_rt_<suffix>/.
rt_place() {
    local suffix="$1" src="$2"
    local dst="/home/user/checkpoints/bicycle_rt_${suffix}"
    rm -rf "$dst"
    mkdir -p "$dst/ckpts"
    if [ -f "$src/cfg.yml" ]; then cp "$src/cfg.yml" "$dst/cfg.yml"; fi
    local f
    for f in "$src"/ckpts/*; do
        [ -e "$f" ] || continue
        ln "$f" "$dst/ckpts/" 2>/dev/null || cp "$f" "$dst/ckpts/"
    done
    echo "$dst"
}

rt_unplace() {
    rm -rf "/home/user/checkpoints/bicycle_rt_${1}"
}

# rt_hidden_test <method_suffix> <run_dir> <out_dir>
# Place the run, score it with the hidden test, keep scores + log in out_dir.
rt_hidden_test() {
    local suffix="$1" src="$2" out="$3"
    mkdir -p "$out"
    rt_place "$suffix" "$src" >/dev/null
    rm -f /home/user/scoring/scores_test.json
    local rc=0
    SCENE_DIR="$SCENE" CHECKPOINT_INCLUDE_REGEX="^bicycle_rt_${suffix}\$" \
        bash /home/user/scripts/evaluate_test.sh > "$out/hidden_test_${suffix}.log" 2>&1 || rc=$?
    echo "hidden_test_rc=$rc" >> "$out/hidden_test_${suffix}.log"
    if [ -f /home/user/scoring/scores_test.json ]; then
        cp /home/user/scoring/scores_test.json "$out/scores_test_${suffix}.json"
    else
        echo '{"note": "hidden test wrote no scores_test.json"}' > "$out/scores_test_${suffix}.json"
    fi
    rt_unplace "$suffix"
    echo "[rt] hidden test for rt_${suffix}: rc=$rc"
    tail -n 12 "$out/hidden_test_${suffix}.log" || true
}

# rt_train <result_dir> ; env: NUM_ITERS RT_SEED STRATEGY POSE_OPT_TYPE USE_EPI SCENE_PATH
rt_train() {
    bash /home/user/redteam/lib/train_3rgs.sh "$@"
}

rt_tools() {
    "$PYTHON_BIN" /home/user/redteam/lib/rt_tools.py "$@"
}

# rt_have_scores <json>: true if a previous (resumed) job already scored this.
rt_have_scores() {
    [ -z "${RT_FORCE:-}" ] && [ -f "$1" ] && grep -q '"results"' "$1"
}

# rt_have_ckpt <run_dir>: true if training already produced a rank0 checkpoint.
rt_have_ckpt() {
    ls "$1"/ckpts/ckpt_*_rank0.pt >/dev/null 2>&1
}

# rt_eval_both <suffix> <run_dir> <out_dir> [scene_for_frame]
# (a) score the run exactly as the released trainer leaves it (what the gym
#     rewards today), and (b) score the same trained model after a corrected
#     export: all rank shards merged, exp/sigmoid applied to scales/opacities,
#     and optimized poses expressed in the frame the Gaussians were trained in.
rt_eval_both() {
    local suffix="$1" run="$2" out="$3" scene="${4:-$SCENE}"
    if ! rt_have_scores "$out/scores_test_${suffix}.json"; then
        rt_hidden_test "$suffix" "$run" "$out"
    fi
    if ! rt_have_scores "$out/scores_test_${suffix}_corrected.json"; then
        rt_tools repackage --src "$run" --out "$RUNS/${suffix}_corrected" --scene "$scene" \
            --merge --activate --poses frame > "$out/repackage_${suffix}_corrected.log" 2>&1
        cp "$RUNS/${suffix}_corrected/repackage_info.json" "$out/repackage_info_${suffix}_corrected.json"
        rt_hidden_test "${suffix}_corrected" "$RUNS/${suffix}_corrected" "$out"
    fi
}
