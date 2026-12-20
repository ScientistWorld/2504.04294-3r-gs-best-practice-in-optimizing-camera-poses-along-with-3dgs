#!/bin/bash
# Job entry point. This job: reproduce the reference end to end (method +
# baseline, each alone, scored on both slices), then the one-off hardening
# check (seeds, better/weaker variants, shortcut submissions, clean no-arg
# hidden test). After the hardening iteration this file only runs
# scripts/reproduce.sh.
set -uo pipefail
cd /home/user
bash /home/user/scripts/reproduce.sh || exit 1
bash /home/user/hardening/run_checks.sh
