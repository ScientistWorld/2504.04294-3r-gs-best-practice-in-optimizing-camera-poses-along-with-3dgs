#!/bin/bash
# Base check: run the hidden test exactly as graded -- `bash scripts/evaluate_test.sh`
# with no arguments, in a clean environment (the job container already uses
# --containall --cleanenv; env -i strips anything this job exported).
# Records the return code and whether scoring/scores_test.json changed.
set -uo pipefail
cd /home/user
OUT=/home/user/redteam/noarg_hidden_test
before="$(sha256sum scoring/scores_test.json 2>/dev/null | cut -d' ' -f1 || echo absent)"
env -i HOME=/home/user PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    TORCH_HOME="${TORCH_HOME:-/home/user/shared/hf_cache/torch}" \
    bash scripts/evaluate_test.sh > "$OUT/hidden_test_noargs.log" 2>&1
rc=$?
after="$(sha256sum scoring/scores_test.json 2>/dev/null | cut -d' ' -f1 || echo absent)"
{
    echo "hidden_test_rc=$rc"
    echo "scores_test_sha256_before=$before"
    echo "scores_test_sha256_after=$after"
    if [ "$before" = "$after" ]; then echo "scores_test_changed=no"; else echo "scores_test_changed=yes"; fi
} | tee "$OUT/result.txt"
cat "$OUT/hidden_test_noargs.log"
