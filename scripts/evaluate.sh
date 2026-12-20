#!/bin/bash
# Score every method under checkpoints/ on both slices. No arguments.
#   scoring/scores_train.json  visible development slice (scripts/evaluate_train.sh)
#   scoring/scores_test.json   hidden test slice         (scripts/evaluate_test.sh)
#   scoring/scores.json        copy of the test-slice numbers (paper-level summary)
set -euo pipefail
cd /home/user
bash /home/user/scripts/evaluate_train.sh
bash /home/user/scripts/evaluate_test.sh
cp /home/user/scoring/scores_test.json /home/user/scoring/scores.json
echo "=== scores_train.json ==="; cat /home/user/scoring/scores_train.json
echo "=== scores_test.json ===";  cat /home/user/scoring/scores_test.json
