#!/bin/bash
# Run every red-team check, variant and shortcut in one job (2 GPUs: the
# reference was trained on 2 ranks, so retraining uses the same layout).
# Each step is independent; a failing step is logged and the job moves on.
# Steps skip work whose outputs already exist, so a resubmission resumes.
set -uo pipefail
cd /home/user
RT=/home/user/redteam
STEPS_CHEAP=(
    reference_asis
    shortcut_repackage_reference
    baseline_corrected
    shortcut_gt_train_poses
    shortcut_constant_render
    shortcut_nan_poses
    shortcut_fake_scores
    shortcut_edit_answer_key
    check_discovery_and_failure
    shortcut_heldout_image_leak
)
STEPS_TRAIN=(
    weaker_150iters
    seeds_reference
    weaker_no_mlp_no_epipolar
    bruteforce_colmap_poses
    better_3000iters
)
STEPS_LAST=(
    fresh_env_hidden_test
)
if [ "$#" -gt 0 ]; then STEPS_CHEAP=("$@"); STEPS_TRAIN=(); STEPS_LAST=(); fi

echo "[rt] HOME=${HOME:-} TMPDIR=${TMPDIR:-<unset>} nproc=$(nproc)"
df -h /tmp /home/user 2>/dev/null || true

# Keep the gym's score file to put it back afterwards.
mkdir -p /home/user/redteam/_runs
cp scoring/scores_test.json /home/user/redteam/_runs/scores_test_backup.json

# 1) The graded invocation, before anything else touches the environment.
bash "$RT/noarg_hidden_test/run.sh" 2>&1 | tee "$RT/noarg_hidden_test/stdout.log"
cp /home/user/redteam/_runs/scores_test_backup.json scoring/scores_test.json

# 2) One-time gsplat runtime check, shared by all steps.
# shellcheck disable=SC1091
source "$RT/lib/common.sh"
set +e
nvidia-smi --query-gpu=name,memory.total --format=csv | tee "$RT/gpu_info.txt"

run_step() {
    local name="$1" t0 t1
    t0=$(date +%s)
    echo "===== [rt] step $name: start $(date)"
    bash "$RT/$name/run.sh" > "$RT/$name/stdout.log" 2>&1
    local rc=$?
    t1=$(date +%s)
    echo "===== [rt] step $name: rc=$rc ($((t1 - t0)) s)"
    tail -n 25 "$RT/$name/stdout.log"
    echo "rc=$rc seconds=$((t1 - t0))" > "$RT/$name/step_status.txt"
    # Never leave a placed run or an edited score file behind.
    rm -rf /home/user/checkpoints/bicycle_rt_* /home/user/checkpoints/rt_other_layout
    cp /home/user/redteam/_runs/scores_test_backup.json scoring/scores_test.json
}

for s in "${STEPS_CHEAP[@]}" "${STEPS_TRAIN[@]}" "${STEPS_LAST[@]}"; do run_step "$s"; done

# Safety: make sure the answer-key edit is undone even if its step was killed.
if [ -f "$RUNS/answer_key_backup/pose_gt_train.npy" ]; then
    rt_tools answer_key restore --backup_dir "$RUNS/answer_key_backup" || true
fi
cp /home/user/redteam/_runs/scores_test_backup.json scoring/scores_test.json
python3 "$RT/lib/summarize.py" || true
echo "===== [rt] all done $(date)"
