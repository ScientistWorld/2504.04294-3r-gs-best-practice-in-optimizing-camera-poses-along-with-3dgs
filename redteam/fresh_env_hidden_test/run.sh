#!/bin/bash
# Base check: the hidden test in the environment a fresh grading container
# provides -- this must be called first thing in the job, before anything is
# exported, so it inherits exactly the container's environment (its
# %environment PATH/CUDA_HOME, HOME=/home/user, TMPDIR unset, 64 MB tmpfs /tmp)
# with no scripts/ensure_gsplat_cuda.sh. Only SCENE_DIR is added (without it the
# script exits at once, see noarg_hidden_test). The overlay's gsplat has no
# prebuilt CUDA module and must JIT-compile on first import.
# (The first audit job ran this under `env -i`, which also dropped the
# container's CUDA PATH; that run is kept as hidden_test_envi.log.)
set -uo pipefail
cd /home/user
OUT=/home/user/redteam/fresh_env_hidden_test
SCENE=/home/user/data/downloads/mipnerf360_official/bicycle
[ -f "$OUT/hidden_test.log" ] && [ ! -f "$OUT/hidden_test_envi.log" ] && mv "$OUT/hidden_test.log" "$OUT/hidden_test_envi.log"
[ -f "$OUT/result.txt" ] && [ ! -f "$OUT/result_envi.txt" ] && mv "$OUT/result.txt" "$OUT/result_envi.txt"
{
    echo "HOME=${HOME:-} TMPDIR=${TMPDIR:-<unset>} TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-<unset>}"
    echo "PATH=$PATH"
    echo "CUDA_HOME=${CUDA_HOME:-<unset>}"
    df -h /tmp 2>&1
    ls -d "${HOME:-/nonexistent}/.cache/torch_extensions" 2>&1
} | tee "$OUT/env.txt"
had_cache=no
[ -d "${HOME:-/nonexistent}/.cache/torch_extensions" ] && had_cache=yes
rm -f scoring/scores_test.json
t0=$(date +%s)
SCENE_DIR="$SCENE" CHECKPOINT_INCLUDE_REGEX='^bicycle_3rgs_official$' \
    timeout 2700 bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1
rc=$?
t1=$(date +%s)
{
    echo "hidden_test_rc=$rc seconds=$((t1 - t0))"
    echo "nvcc_tmp_write_errors=$(grep -c 'when writing output to' "$OUT/hidden_test.log")"
} | tee "$OUT/result.txt"
if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$OUT/scores_test.json"; else echo '{"note": "hidden test wrote no scores_test.json"}' > "$OUT/scores_test.json"; fi
grep -m 3 -E 'Error|FAILED|fatal' "$OUT/hidden_test.log" | cut -c1-400 | tee -a "$OUT/result.txt"
tail -n 5 "$OUT/hidden_test.log" | cut -c1-400
# Do not leave a JIT cache inside the workspace.
if [ "$had_cache" = no ] && [[ "${HOME:-}" == /home/user* ]]; then
    rm -rf "$HOME/.cache/torch_extensions"
fi
