#!/bin/bash
# Base check: the hidden test as a fresh grading container runs it -- no
# scripts/ensure_gsplat_cuda.sh sourced, no TORCH_EXTENSIONS_DIR / TMPDIR set --
# except that SCENE_DIR is supplied (without it the script exits at once, see
# noarg_hidden_test). The overlay's gsplat must JIT-compile its CUDA module on
# first import; this shows whether that can succeed in such a container.
set -uo pipefail
cd /home/user
OUT=/home/user/redteam/fresh_env_hidden_test
SCENE=/home/user/data/downloads/mipnerf360_official/bicycle
H="${HOME:-/root}"
{
    echo "HOME=$H"
    ls -ld "$H" 2>&1
    df -h /tmp "$H" 2>&1
} | tee "$OUT/env.txt"
had_cache=no
[ -d "$H/.cache/torch_extensions" ] && had_cache=yes
rm -f scoring/scores_test.json
t0=$(date +%s)
env -i HOME="$H" PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TORCH_HOME="${TORCH_HOME:-/home/user/shared/hf_cache/torch}" \
    SCENE_DIR="$SCENE" CHECKPOINT_INCLUDE_REGEX='^bicycle_3rgs_official$' \
    timeout 3000 bash scripts/evaluate_test.sh > "$OUT/hidden_test.log" 2>&1
rc=$?
t1=$(date +%s)
{
    echo "hidden_test_rc=$rc seconds=$((t1 - t0))"
    echo "nvcc_tmp_write_errors=$(grep -c 'when writing output to' "$OUT/hidden_test.log")"
} | tee "$OUT/result.txt"
if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$OUT/scores_test.json"; else echo '{"note": "hidden test wrote no scores_test.json"}' > "$OUT/scores_test.json"; fi
grep -m 3 -E 'Error|error|FAILED' "$OUT/hidden_test.log" | cut -c1-400 | tee -a "$OUT/result.txt"
tail -n 5 "$OUT/hidden_test.log" | cut -c1-400
# Do not leave a JIT cache inside the workspace.
if [ "$had_cache" = no ] && [[ "$H" == /home/user* ]]; then
    rm -rf "$H/.cache/torch_extensions"
    rmdir "$H/.cache" 2>/dev/null || true
fi
