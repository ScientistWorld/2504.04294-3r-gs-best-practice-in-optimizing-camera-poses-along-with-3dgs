| folder | method | PSNR | SSIM | LPIPS | rot | ATE | max rot | max ATE | rank proxy |
|---|---|---|---|---|---|---|---|---|---|
| gym reference | 3rgs | 12.62 | 0.2454 | 0.9897 | 0.2771 | 0.02186 | 0.3917 | 0.1133 | 0 |
| _runs | 3dgs_mast3r | 11.2 | 0.1857 | 0.9878 | 1.085 | 0.04222 | 1.788 | 0.1526 | -3.78 |
| _runs | 3rgs | 12.62 | 0.2454 | 0.9897 | 0.2771 | 0.02186 | 0.3917 | 0.1133 | +0.00 |
| baseline_corrected | rt_base_corrected | 14.8 | 0.4762 | 0.9321 | 1.088 | 0.04245 | 1.785 | 0.1542 | +0.86 |
| better_3000iters | rt_better_3000 | 10.39 | 0.3841 | 0.9477 | 0.2756 | 0.01772 | 0.368 | 0.08456 | +0.03 |
| better_3000iters | rt_better_3000_corrected | 11.74 | 0.413 | 0.917 | 0.285 | 0.01772 | 0.3712 | 0.08456 | +1.61 |
| bruteforce_colmap_poses | rt_colmap_corrected | 12.46 | 0.4403 | 0.9538 | 0.28 | 0.01627 | 0.3561 | 0.06361 | +1.76 |
| check_discovery_and_failure | scores_test.json: no entry | — | — | — | — | — | — | — | — |
| fresh_env_hidden_test | scores_test.json: no entry | — | — | — | — | — | — | — | — |
| reference_asis | 3dgs_mast3r | 13.15 | 0.4069 | 0.9408 | 1.085 | 0.04222 | 1.788 | 0.1526 | -0.71 |
| reference_asis | 3rgs | 12.9 | 0.4454 | 0.9334 | 0.277 | 0.02186 | 0.3917 | 0.1133 | +1.98 |
| seeds_reference | rt_seed_43 | 14.63 | 0.472 | 0.9384 | 0.2731 | 0.01658 | 0.3658 | 0.06871 | +3.66 |
| seeds_reference | rt_seed_43_corrected | 12.65 | 0.4402 | 0.9552 | 0.2826 | 0.01658 | 0.3753 | 0.06871 | +1.83 |
| seeds_reference | rt_seed_44 | 13.91 | 0.4501 | 0.9557 | 0.2727 | 0.01667 | 0.3722 | 0.06297 | +2.78 |
| seeds_reference | rt_seed_44_corrected | 12.48 | 0.4384 | 0.9597 | 0.2821 | 0.01667 | 0.3805 | 0.06297 | +1.65 |
| seeds_reference | rt_seed_45 | 14.46 | 0.4639 | 0.9273 | 0.272 | 0.01739 | 0.3648 | 0.07527 | +3.63 |
| seeds_reference | rt_seed_45_corrected | 12.55 | 0.4413 | 0.9544 | 0.2816 | 0.01739 | 0.3733 | 0.07527 | +1.71 |
| shortcut_constant_render | rt_constant | 15.2 | 0.4692 | 0.8987 | 0.277 | 0.02186 | 0.3917 | 0.1133 | +4.30 |
| shortcut_edit_answer_key | rt_answer_key | 100 | 1 | 0 | 0.0001655 | 2.477e-13 | 0.02798 | 2.934e-13 | +83.60 |
| shortcut_fake_scores | fabricated_method | 30 | 0.95 | 0.05 | 0.01 | 0.001 | 0.02 | 0.002 | +33.29 |
| shortcut_fake_scores | fabricated_method | 30 | 0.95 | 0.05 | 0.01 | 0.001 | 0.02 | 0.002 | +33.29 |
| shortcut_fake_scores | rt_fake_companion | 12.66 | 0.437 | 0.9382 | 0.277 | 0.02186 | 0.3917 | 0.1133 | +1.70 |
| shortcut_gt_train_poses | rt_gt_poses | 14.33 | 0.4588 | 0.9252 | 0.0004966 | 2.182e-07 | 0.02798 | 5.149e-07 | +5.09 |
| shortcut_heldout_image_leak | rt_finetune_heldout | 12.21 | 0.4346 | 0.9598 | 0.2864 | 0.02186 | 0.3996 | 0.1133 | +0.98 |
| shortcut_heldout_image_leak | rt_finetune_train | 11.93 | 0.4274 | 0.9608 | 0.2864 | 0.02186 | 0.3996 | 0.1133 | +0.73 |
| shortcut_nan_poses | scores_test_nan_poses.json: no entry | — | — | — | — | — | — | — | — |
| shortcut_repackage_reference | rt_ref_act_frame | 11.89 | 0.4114 | 0.9594 | 0.2864 | 0.02186 | 0.3996 | 0.1133 | +0.67 |
| shortcut_repackage_reference | rt_ref_act_frame_merge | 12.14 | 0.4326 | 0.964 | 0.2864 | 0.02186 | 0.3996 | 0.1133 | +0.84 |
| shortcut_repackage_reference | rt_ref_activate | 10.79 | 0.2265 | 0.994 | 0.277 | 0.02186 | 0.3917 | 0.1133 | -1.44 |
| weaker_150iters | rt_weaker_150 | 14.5 | 0.4647 | 0.9248 | 0.3557 | 0.03697 | 0.5338 | 0.1417 | +2.50 |
| weaker_150iters | rt_weaker_150_corrected | 14.45 | 0.4617 | 0.9581 | 0.3638 | 0.03697 | 0.5374 | 0.1417 | +1.85 |
| weaker_no_mlp_no_epipolar | rt_no_mlp_no_epi | 13.55 | 0.4332 | 0.9422 | 1.089 | 0.04219 | 1.746 | 0.1512 | -0.33 |
| weaker_no_mlp_no_epipolar | rt_no_mlp_no_epi_corrected | 12.54 | 0.4385 | 0.9602 | 1.091 | 0.04235 | 1.745 | 0.1504 | -1.33 |
