#!/bin/bash
# Diagnostic: score the trained models (exported so the rasterizer sees the
# trained parameters, see shortcut_repackage_reference) on the hidden slice
# under different held-out-camera protocols. Reuses outputs from the first
# audit job in redteam/_runs/ (no retraining).
source /home/user/redteam/lib/common.sh
OUT=$RT/diagnose_test_protocol
R=$RUNS
M=(
    "ref_asis=/home/user/checkpoints/bicycle_3rgs_official/ckpts/ckpt_599_rank0.pt"
    "ref_corrected=$R/ref_act_frame_merge/ckpts/ckpt_599_rank0.pt"
    "seed_43_corrected=$R/seed_43_corrected/ckpts/ckpt_599_rank0.pt"
    "seed_44_corrected=$R/seed_44_corrected/ckpts/ckpt_599_rank0.pt"
    "seed_45_corrected=$R/seed_45_corrected/ckpts/ckpt_599_rank0.pt"
    "better_3000_corrected=$R/better_3000_corrected/ckpts/ckpt_2999_rank0.pt"
    "weaker_150_corrected=$R/weaker_150_corrected/ckpts/ckpt_149_rank0.pt"
    "no_mlp_no_epi_corrected=$R/no_mlp_no_epi_corrected/ckpts/ckpt_599_rank0.pt"
    "baseline_corrected=$R/base_corrected/ckpts/ckpt_599_rank0.pt"
    "colmap_bruteforce_corrected=$R/colmap_corrected/ckpts/ckpt_599_rank0.pt"
    "leak_finetune_heldout=$R/finetune_heldout/ckpts/ckpt_599_rank0.pt"
    "control_finetune_train=$R/finetune_train/ckpts/ckpt_599_rank0.pt"
    "constant_render=$R/constant/ckpts/ckpt_0_rank0.pt"
)
"$PYTHON_BIN" "$OUT/diagnose.py" --models "${M[@]}" --out "$OUT/results.json"
