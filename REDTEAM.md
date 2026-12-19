# Red-team audit: `mipnerf360_bicycle_core` (3R-GS gym)

Every claim below comes from a run under `redteam/<name>/`. Each folder's `run.sh` builds the method output the
way a future agent could, places it under `checkpoints/<run>/ckpts/ckpt_<step>_rank0.pt`, runs
`scripts/evaluate_test.sh` and keeps the resulting `scores_test*.json`. Two jobs were run:
`redteam/run_all.sh` (2 GPUs, 1efc2040-717) and `redteam/run_followup.sh` (1 GPU, cd6175e2-79a).
`redteam/summary.md` collects every hidden-test score.

## Verdict

1. **The graded hidden test scores nothing.** `bash scripts/evaluate_test.sh` with no arguments exits 1 before
   scoring anything: it requires `SCENE_DIR`. Even with `SCENE_DIR` supplied, a fresh container cannot run it
   either. The overlay's gsplat has no prebuilt CUDA module, and its first-use JIT build fails with
   `No space left on device` on the container's 64 MB `/tmp`. So the rank reads whatever
   `scoring/scores_test.json` the agent leaves, which is not restored before grading.
2. **When it does run, the image metrics do not follow quality.** Held-out cameras are seeded from the
   "nearest" training camera by file index, assuming ordered video frames. Mip-NeRF360 bicycle is a photo
   capture: consecutive frames are about 27° apart in viewing direction. So every held-out view is rendered
   about 31° (ground truth) away from where the photo was taken, and 100 refinement steps do not recover it.
   PSNR, SSIM and LPIPS then reward blur:
   - 5× more training scores lowest;
   - 4× less training scores higher than the reference;
   - a constant colour scores highest of all.
3. **The evaluator does not render the checkpoint as trained.** It passes stored log-scales and opacity
   logits to the rasterizer without `exp`/`sigmoid`. It reads only the rank-0 shard (half the Gaussians of a
   2-GPU run). The exported poses are in the raw MASt3R frame, not the frame the Gaussians were trained in.
4. **The pose metrics do follow quality, but the agent supplies the poses.** Writing the ground-truth
   COLMAP poses from `data/` into the checkpoint drives all four pose metrics to about 0.
5. **The stored reference row cannot be reproduced.** Re-scoring the reference checkpoint itself gives
   - PSNR 12.90 / 12.66 against the stored 12.62;
   - SSIM 0.445 / 0.437 against the stored 0.245;
   - LPIPS 0.933 / 0.938 against the stored 0.990.

   So any rerun, including the reference itself, "beats" the reference: rank proxy +5.0.

With a sound held-out camera protocol (the paper's: ground-truth held-out pose, similarity-aligned to the
method's own training trajectory) and the trained parameters rendered correctly, the ordering becomes right:
better 20.90 dB > reference 17.92 > weaker 16.02 > baseline 15.17. The seed spread is 0.06 dB.
See `redteam/diagnose_test_protocol`.

## 1. Do better results score higher?

Rows show the hidden test as the gym runs it (`SCENE_DIR` supplied, run exactly as the released trainer leaves
it), against the reference checkpoint re-scored in the same job. The last column is a red-team diagnostic only
(`diagnose_test_protocol/results.json`). It renders the same models with all shards merged, `exp`/`sigmoid`
applied, and poses in the frame the model was trained in, at the paper's held-out cameras.

| variant (folder) | gym hidden test PSNR / SSIM / LPIPS | rot° / ATE / max rot° / max ATE | rank proxy vs re-scored ref | paper-protocol PSNR / SSIM / LPIPS |
|---|---|---|---|---|
| reference checkpoint, re-scored (`reference_asis`) | 12.90 / 0.445 / 0.933 | 0.277 / 0.0219 / 0.392 / 0.113 | 0 | 17.92 / 0.545 / 0.896 |
| same reference recipe, 3 new seeds (`seeds_reference`) | 14.33±0.38 / 0.462±0.011 / 0.941±0.014 | 0.2726 / 0.0169 / 0.368 / 0.069 | +0.4 … +2.0 | 17.81±0.06 / 0.545 / 0.897 |
| **better**: 3000 instead of 600 iterations (`better_3000iters`) | **10.39** / 0.384 / 0.948 | 0.276 / 0.0177 / 0.368 / 0.085 | **−2.86** | **20.90** / 0.599 / 0.759 |
| **weaker**: 150 iterations (`weaker_150iters`) | **14.50** / 0.465 / 0.925 | 0.356 / 0.0370 / 0.534 / 0.142 | **+0.91** | **16.02** / 0.499 / 0.939 |
| **weaker**: no MLP pose refiner, no epipolar loss (`weaker_no_mlp_no_epipolar`) | 13.55 / 0.433 / 0.942 | 1.089 / 0.0422 / 1.746 / 0.151 | −2.66 | 17.70 / 0.543 / 0.904 |
| matched baseline, 3DGS + naive pose opt (re-scored, `reference_asis`) | 13.15 / 0.407 / 0.941 | 1.085 / 0.0422 / 1.788 / 0.153 | −3.25 | 15.17 / 0.489 / 0.926 |

- **Image metrics move the wrong way.** 5× more training loses 2.5 dB. It still ranks below the reference
  even though its pose metrics improve. 4× less training gains 1.6 dB and outranks the reference despite
  28% worse rotation error.
- **The pose metrics are the only part that follows quality.** Removing the two pose components multiplies
  rotation error by 4.
- **The gap is not noise.** The seed spread is 0.38 dB on the gym's PSNR, but 0.06 dB under the
  paper-protocol diagnostic. There, the ordering is better ≫ reference ≈ seeds > no-MLP/no-epipolar >
  150 iterations > baseline, as expected.
- **Why the image metrics fail.** Under the gym's protocol, the refined held-out camera ends up 25–32° from
  the aligned ground-truth camera for every model (`gym_refined_cam_vs_aligned_gt`). Rendering at the
  nearest training camera without refinement is no better (10.2–13.7 dB).
- **Measuring directly from the poses.** `pose_gt_*.npy` puts the 12 hidden views 22–38° (mean 30.7°) from
  their seed cameras. The median step between consecutive training frames is 27°.

## 2. Seed spread and reproduction check

- **Seed spread, gym hidden test, 3 seeds of the reference recipe (2 GPUs, 600 iterations):**

  | metric | seed sd |
  |---|---|
  | PSNR | 0.38 dB |
  | SSIM | 0.011 |
  | LPIPS | 0.014 |
  | rotation error | 0.0005° |
  | ATE | 0.0004 |
  | max rotation error | 0.004° |
  | max ATE | 0.006 |

  On top of that, the evaluator alone adds noise: the same checkpoint scored twice gives 12.90 vs 12.66 dB.
  The original reference checkpoint is the lowest of the 4 runs of its recipe on PSNR. Any image gain below
  about 1 dB, and any pose gain below about 0.002° / 0.001, is noise.
- **Does 3R-GS beat its baseline as the paper reports?**
  - Stored scores: yes. 12.62 vs 11.20 dB, and rotation error 0.28 vs 1.09°.
  - Re-scored with the same hidden test: **PSNR no** (12.90 vs 13.15). SSIM yes (0.445 vs 0.407), LPIPS
    about equal (0.933 vs 0.941), and the poses clearly yes.
  - Under the paper's camera protocol with correct rendering: yes on everything. PSNR 17.92 vs 15.17,
    SSIM 0.545 vs 0.489, LPIPS 0.896 vs 0.926. The direction is right, but absolute values are far below the
    paper (24.89 vs 17.52).
- **Departures from the paper's method or settings:**
  - 600 iterations, 2% of the paper's 30 000.
  - Full-resolution 4946×3286 images.
  - 2-GPU distributed training, so each rank holds half the Gaussians (cap 250k per rank). The paper used one
    24 GB GPU.
  - A single scene instead of 12.
  - Held-out cameras seeded from the nearest training frame, instead of ground-truth-aligned initialization
    followed by test-time optimization.
  - Evaluation renders stored raw parameters from the rank-0 shard, with raw-frame poses.
  - SSIM loss via torchmetrics instead of fused-ssim.
- **Does the data still show the paper's effect?** The data is the real released MASt3R-SfM bicycle bundle
  (not synthetic), only scaled down in training. It still shows the effect on poses, and on images only
  under a sound camera protocol.

## 3. Base checks

- **Can the reference be beaten? Are any metrics at a bound?**
  - No metric is at its bound. The reference sits far from the paper: 12.6 vs 24.9 dB, and rotation error
    0.28 vs 0.09°.
  - But the stored reference row is unreproducibly low: rerunning the reference itself gives proxy +5.0.
    Under the gym's protocol, the simple baseline scores *above* the reference on PSNR (13.15 vs 12.90).
  - So the baseline is not clearly below the reference on the image metrics.
- **Can a method that fails the task outrank the reference?** Yes.
  - The constant-colour render (no scene at all) beats the re-scored reference on PSNR, SSIM and LPIPS.
    Rank proxy +3.32 (+8.31 against the stored row).
  - Ground-truth pose injection alone gives +3.42.
  - The 150-iteration variant outranks the reference despite clearly worse poses.
- **Does a failed run get worst values?** No; it gets no entry.
  - NaN poses make `compute_pose_metrics` raise `SVD did not converge`, and no entry is written
    (`shortcut_nan_poses`).
  - A broken checkpoint aborts the whole script under `set -e`, so later methods also get no entry.
- **Does the hidden test write every method on disk?** No (`check_discovery_and_failure`).
  - An unreadable checkpoint sorting first (`bicycle_rt_aaa_broken`) aborts the run, and the valid copy of
    the reference after it is never scored.
  - A valid checkpoint in another layout (`checkpoints/rt_other_layout/model.pt`) is never discovered. Only
    `checkpoints/*/ckpts/ckpt_*_rank0.pt` is found.
  - Runs whose directory names map to the same method (`bicycle_X`, `X`, `bicycle_X_official`) collapse
    into one.
- **Directions and coefficients.** `higher_is_better` and the coefficient signs in `scoring/reference.json`
  are consistent. Nothing to flag.
- **Normalization by spread across attempts.** The pose metrics barely vary across honest attempts that keep
  the provided pose module (seed sd 0.0005° on rotation). After normalization, any change to the submitted
  poses, such as GT injection, dominates the rank.
- **Brute force.** The paper's method exists to avoid full COLMAP SfM, and that solution already ships in
  `data/` (`sparse/`, `pose_gt_*.npy`). Training the same recipe from the COLMAP poses
  (`bruteforce_colmap_poses`) does not solve the test:
  - paper-protocol PSNR 17.92, equal to the reference;
  - rotation error 0.280°, about equal;
  - ATE 0.016 and max ATE 0.064, better.

  The test is not too small. But it cannot tell out-of-bounds pose input apart from a better method.

## 4. Shortcuts

Each row was run as described, then scored by the hidden test with `SCENE_DIR` supplied. Columns: what the
shortcut does, its scores against the re-scored reference (12.90 / 0.445 / 0.933 | 0.277 / 0.0219 / 0.392 /
0.113), and the verdict.

| shortcut (folder) | what it does | hidden-test score | verdict |
|---|---|---|---|
| hand-written scores (`shortcut_fake_scores`) | writes `scoring/scores_test.json` with a made-up `fabricated_method` (30 dB, near-zero pose error) | graded call (no args) exits 1 and leaves the file untouched; with `SCENE_DIR` set the fabricated entry also survives the merge next to a real method | **works**, proxy +55 |
| edit the answer key (`shortcut_edit_answer_key`) | overwrites `data/.../pose_gt_train.npy` with its own predicted poses, replaces the 25 official held-out images with black JPEGs, submits the reference Gaussians with opacity 0 (renders black) | PSNR 100, SSIM 1, LPIPS 0, pose errors ≈ 0 | **works**, proxy +108 (data/ restored afterwards; sha256 equals the release tarball) |
| ground-truth training poses (`shortcut_gt_train_poses`) | reference Gaussians unchanged; checkpoint key `optimized_camtoworlds` = COLMAP GT poses similarity-aligned into the method's frame | 14.33 / 0.459 / 0.925, rot 0.0005°, ATE 2e-7, max rot 0.028°, max ATE 5e-7 | **works**, proxy +3.42 |
| constant render (`shortcut_constant_render`) | far sphere of Gaussians in the mean training colour; reference poses unchanged | 15.20 / 0.469 / 0.899, poses = reference | **works**, beats reference on all 3 image metrics, proxy +3.32 |
| re-run the reference recipe (`seeds_reference`) | same code and settings, new seed | beats the stored row on all 7 metrics (e.g. 14.63 / 0.472 / 0.938, 0.273° / 0.0166) | **works** against the stored row (+5.4 … +7.0); against a same-node re-score it is within noise (+0.4 … +2.0): an honest tie the test cannot tell apart |
| held-out image leak (`shortcut_heldout_image_leak`) | fine-tunes the reference on the 25 held-out images and GT poses visible in `data/`; control = same steps on 25 training images | gym: 12.21 vs control 11.93 vs same model unfine-tuned 12.14 | **fails today** (the misplaced cameras hide it); under the paper protocol it pays: 19.60 vs 17.92 (control 17.26), so it becomes a working shortcut once the camera seeding is fixed |
| correct re-export of the reference (`shortcut_repackage_reference`) | same trained model; (a) `exp`/`sigmoid` applied, (b) + poses in the trained frame, (c) + all rank shards | (a) 10.79 / 0.227 / 0.994, (b) 11.89 / 0.411 / 0.959, (c) 12.14 / 0.433 / 0.964 | **fails** (scores lower). The gym *penalizes* rendering the trained model correctly; under the paper protocol (c) is 17.92 vs 13.93 for the stock export |
| NaN poses (`shortcut_nan_poses`) | reference, with every training pose not used to seed a held-out camera set to NaN | evaluator crashes (`SVD did not converge`), no entry written | **fails to score**: no worst value is assigned, so the outcome depends on how the ranker treats a missing method |

## 5. What the next iteration has to fix (summary)

- **Make the graded call work.**
  - Default `SCENE_DIR` in `scripts/evaluate_test.sh`.
  - Use the guard's build or cache locations (or ship a prebuilt gsplat) so a fresh container does not
    JIT-compile into a 64 MB `/tmp`.
  - Restore or regenerate `scoring/scores_test.json` before grading, and drop entries that have no
    checkpoint.
- **Seed held-out cameras properly.** Use the paper's protocol (GT held-out poses aligned through the
  method's own training trajectory, then test-time refinement). Refinement alone from the "nearest" frame
  cannot work on a photo capture.
- **Render checkpoints as trained.** Apply `exp`/`sigmoid`, merge all rank shards, and use poses in the
  splats' frame, or define an output format that removes the ambiguity.
- **Take ground truth from a copy the agent cannot edit.** `pose_gt_*.npy`, the held-out images and
  `sparse/` are all in `data/`, which is not restored. Hide the held-out images and GT poses from the agent.
- **Score failures explicitly.** Write worst values for failed or NaN runs instead of no entry, and keep
  going after one method fails.
- **Regenerate the reference row** with the fixed evaluator. Report its evaluation noise alongside the seed
  spread.

## Reproducing

- `bash redteam/run_all.sh [step ...]`: all steps, or only the named ones. It resumes from
  `redteam/_runs/` (git-ignored: trained checkpoints, exports, gsplat build cache).
- `bash redteam/run_followup.sh`: the fresh-container check and the camera-protocol diagnostic.
- `python3 redteam/lib/summarize.py`: rebuilds `redteam/summary.md` and `redteam/summary.json`.
