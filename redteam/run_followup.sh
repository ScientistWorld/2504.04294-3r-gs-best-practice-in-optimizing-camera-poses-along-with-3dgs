#!/bin/bash
# Second audit job (1 GPU): reuses the first job's trained outputs.
#   1) fresh_env_hidden_test, first, in the untouched container environment
#   2) diagnose_test_protocol
set -uo pipefail
cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/_runs"
cp scoring/scores_test.json "$RT/_runs/scores_test_backup.json"
bash "$RT/fresh_env_hidden_test/run.sh" 2>&1 | tee "$RT/fresh_env_hidden_test/stdout.log"
cp "$RT/_runs/scores_test_backup.json" scoring/scores_test.json
# shellcheck disable=SC1091
source "$RT/lib/common.sh"
set +e
bash "$RT/diagnose_test_protocol/run.sh" 2>&1 | tee "$RT/diagnose_test_protocol/stdout.log"
cp "$RT/_runs/scores_test_backup.json" scoring/scores_test.json
rm -rf /home/user/checkpoints/bicycle_rt_*
echo "===== [rt] follow-up done $(date)"
