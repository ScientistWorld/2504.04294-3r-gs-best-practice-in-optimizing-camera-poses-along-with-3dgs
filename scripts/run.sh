#!/bin/bash
# TEMPORARY red-team audit job (iteration 10, follow-up). Restored from git afterwards.
# Nothing may be exported before run_followup.sh: its first step must see the
# untouched container environment.
cd /home/user
bash /home/user/redteam/run_followup.sh
