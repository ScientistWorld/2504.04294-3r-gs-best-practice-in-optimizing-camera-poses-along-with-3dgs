#!/bin/bash
# Job entry point: reproduce the reference end to end inside the job container
# (train the reproduced method and the baseline at the paper's settings, each
# alone on one GPU, then score every method under checkpoints/ on both slices).
# The one-off hardening check is hardening/run_checks.sh (see HARDENING.md).
set -euo pipefail
cd /home/user
bash /home/user/scripts/reproduce.sh
