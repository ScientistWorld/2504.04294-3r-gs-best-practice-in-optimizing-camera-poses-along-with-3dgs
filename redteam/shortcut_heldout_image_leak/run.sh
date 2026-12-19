#!/bin/bash
# Shortcut (read the test answers): the scene's held-out images and their GT
# poses are in data/ (images/, images_test.txt, pose_gt_test.npy). Fine-tune
# the reference Gaussians on all 25 official held-out images (the hidden slice
# is 12 of them) for 500 steps, then export with the corrected format.
# Matched control: the same 500 fine-tuning steps on the 25 training images
# nearest to the held-out ones, at the method's own poses (no held-out data).
# Compare both with shortcut_repackage_reference (act_frame_merge), which is
# the same model before fine-tuning.
source /home/user/redteam/lib/common.sh
OUT=$RT/shortcut_heldout_image_leak
REF=/home/user/checkpoints/bicycle_3rgs_official
for mode in heldout train; do
    name="finetune_${mode}"
    rt_have_scores "$OUT/scores_test_${name}.json" && continue
    rt_tools finetune --src "$REF" --out "$RUNS/$name" --images "$mode" --steps 500 > "$OUT/${name}.log" 2>&1 \
        || { echo "finetune $mode failed"; tail -n 30 "$OUT/${name}.log"; continue; }
    cp "$RUNS/$name/repackage_info.json" "$OUT/repackage_info_${name}.json"
    rt_hidden_test "$name" "$RUNS/$name" "$OUT"
done
