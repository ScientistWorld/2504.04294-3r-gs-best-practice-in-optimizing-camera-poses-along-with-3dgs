# Hardening: `mipnerf360_bicycle_core` (3R-GS gym)

First hardening pass, after `REDTEAM.md`. All "after" numbers are the hidden test
(`scripts/evaluate_test.sh`, 12 held-out views, 147 scored training cameras) unless
marked *train*. Raw results: `hardening/results/` (final evaluator) and
`hardening/results_v1_paper_refinement/` (same runs, evaluator before the last
fix below). Rank proxy = Σ |coefficient| × improvement over the reference run /
spread of that metric across the honest attempts scored here (the red team's
definition). Each scoring run is from the job logs in `hardening/results/logs/`.

## Verdict

- **Better results now score higher.** The reference reproduces the paper on
  bicycle: 24.41 dB / 0.714 / 0.251, rotation error 0.063°, ATE 0.0101. The paper
  reports 24.89 / 0.727 / 0.252, 0.09°, 0.013.
- The matched baseline sits far below at 16.95 / 0.284 / 0.572 and 1.06°. The
  paper reports 17.52 / 0.303 / 0.567 and 1.07°.
- A genuinely better variant beats the reference by far more than seed noise.
  Weaker variants, the baseline and every shortcut score below it.
- **The graded call works.** `bash scripts/evaluate_test.sh` with no arguments
  scores every directory under `checkpoints/`. It was checked from a clean
  environment with a fresh gsplat JIT build, and the scores matched exactly.
- **Answers are out of reach.** The method-visible data
  (`data/downloads/bicycle/`) holds only the 169 training images and the
  released MASt3R-SfM bundle. The held-out images and reference poses live only
  in `eval/test/assets/` (hidden) and `eval/train/assets/` (visible dev slice).

## What changed (one design, checked in one training job plus one rescoring job)

1. **Paper settings restored** (were 600 iterations, full resolution, 2-GPU DDP,
   cap 250k per rank).
   - The paper's settings: `images_4`, 30 000 iterations, one GPU, MCMC
     defaults (cap 1M), the official noise init.
   - The trainer is seedable and runs as one process on one GPU (`--gpu`).
   - The training algorithm is untouched. The gym changes are data loading
     only (no GT files, `images_4` + `intrinsics.json`, an in-memory image
     cache) plus an export at the end.
   - The reference trains in 751 s on one H200, the baseline in 1054 s.
2. **One explicit output format.** Every method writes
   `checkpoints/<name>/export.pt`:
   - activated Gaussians;
   - the method's own final training poses, in the Gaussians' frame.

   The evaluator renders exactly that. This removes "renders raw parameters",
   "rank-0 shard only" and "raw MASt3R-frame poses".
3. **Evaluator rewritten** as `eval/test/evaluate.py` and `eval/train/evaluate.py`.
   They are self-contained copies that share no code and import nothing from
   `method/`.
   - Every number is recomputed from `export.pt`. Nothing else in a method
     directory is read.
   - Pose metrics: Umeyama alignment to the reference on the slice's scored
     cameras, then rotation error and ATE (RMSE and max).
   - Image metrics use the paper's protocol. Reference held-out poses are mapped
     into the method's frame through the scored cameras, refined for 100 steps
     (Adam 8e-4 → 1 %, edge-weighted L1, frozen scene), then scored with PSNR,
     SSIM and LPIPS-Alex.
   - Refinement translation is in units of the method's own camera spread, so
     the world's scale and origin don't matter.
   - Last fix: of the 101 poses on the refinement trajectory (starting pose
     included), the one with the lowest image error is kept (see "Noise" below).
4. **Failures score as failed.** A missing or unreadable export gets the worst
   value of every metric. So does any impossible value:
   - non-finite numbers;
   - scales ≤ 0 or opacities outside [0, 1];
   - non-rigid poses or a wrong pose count;
   - more than 16 M Gaussians, or a degenerate trajectory.

   The worst values are PSNR 0, SSIM −1, LPIPS 1, 180°, and the spread or
   diameter of the reference centres. If the evaluator itself cannot start,
   every method gets the worst values. One broken entry never stops the others
   from being scored.
5. **Split.** Test: 12 of the 25 official held-out views, plus the 147 training
   cameras whose index is not a multiple of 8. Train (visible): the other 13
   views and 22 cameras. The visible cameras were reduced from every 4th to every
   8th frame so that there are fewer, farther-apart anchors next to hidden
   cameras.
6. **Leaks removed from disk.** Deleted:
   - the raw and official dataset copies (COLMAP `sparse/`, `pose_gt_*.npy`,
     held-out images, other scenes);
   - the old checkpoints, `redteam/_runs/` (which held GT copies), and the
     pseudo-MASt3R and legacy method code.

   `scripts/download.sh` now fetches both public archives into a staging folder,
   builds `data/downloads/bicycle/`, and deletes the staging folder.
7. **Weights.**
   - The four unscored 12-scene paper tables moved, unchanged, to
     `reference.json:_paper_tables`. They carried 0.85 of the weight but had
     no scores and no runnable data.
   - `mipnerf360_bicycle_core` now has weight 1.0. It is the only measured
     experiment, so its rank is unchanged.
   - Metric coefficients are unchanged. Paper numbers are unchanged.

## Better and weaker variants: before → after

Before = the red team's gym hidden test. After = final evaluator. Proxy = rank
proxy vs the reference run. v1 = paper-exact refinement (no best-pose
selection).

| variant | before: PSNR / proxy | after: PSNR / SSIM / LPIPS · rot° / ATE | after proxy | v1 proxy | paired ΔPSNR vs ref (wins/12) |
|---|---|---|---|---|---|
| reference (3R-GS, seed 42) | 12.90 / 0 (stored row 12.62) | 24.41 / 0.714 / 0.251 · 0.063 / 0.0101 | 0 | 0 | — |
| reference, seeds 43/44/45 | 14.33±0.38 / +0.4…+2.0 | 24.27, 24.18, 24.58 | −0.02, +0.02, +0.03 | −0.27, −0.18, −0.01 | −0.15, −0.23, +0.16 |
| **better**: MCMC cap 3M | — | **25.31 / 0.781 / 0.169** · 0.068 / 0.0099 | **+0.66** | +0.62 | **+0.89±0.55 (11/12)** |
| **better**: cap 3M, 60k iterations | (3000 iters: 10.39 / −2.86) | 24.31 / 0.749 / **0.150** · 0.064 / 0.0094 | **+0.35** | −0.17 | −0.11±0.47 (8/12) |
| weaker: reference at 7k steps | (150 iters: 14.50 / **+0.91**) | 22.13 / 0.536 / 0.492 · 0.160 / 0.0121 | −2.08 | −2.06 | −2.28 (1/12) |
| weaker: no epipolar loss | — | 20.80 / 0.440 / 0.370 · 0.565 / 0.0160 | −3.33 | −3.36 | −3.62 (0/12) |
| weaker: no MLP refiner, no epipolar loss | 13.55 / −2.66 | 17.19 / 0.280 / 0.457 · 1.034 / 0.0270 | −6.77 | −6.94 | −7.22 (0/12) |
| baseline 3DGS + MASt3R-SfM | 13.15 / −3.25 | 16.95 / 0.284 / 0.572 · 1.060 / 0.0362 | −7.81 | −8.01 | −7.47 (0/12) |

- The order is now reference > 7k-step > no epipolar > no refiner > baseline.
  The component order (baseline < MCMC < + MLP refiner < + epipolar loss)
  matches the paper's ablation (Table 6).
- The cap-3M variant beats the reference by 20× the largest seed proxy. Its
  paired PSNR gain is +0.89 dB, winning 11 of 12 views.
- The 60k variant wins on SSIM and LPIPS, ties on PSNR, and ranks above the
  reference.
- *Train* slice, same order: reference 24.27, cap-3M +0.60, 60k +0.44, seeds
  within ±0.11, 7k-step −2.06, no-epipolar −3.25, no-refiner −6.57, baseline
  −7.97. The train and test slices are now at comparable difficulty (24.27 vs
  24.41 dB).

## Noise

- **Seeds** (test, n = 4): PSNR 24.36 ± 0.17, SSIM 0.716 ± 0.010,
  LPIPS 0.246 ± 0.004, rotation 0.0639 ± 0.0026°, ATE 0.0101 ± 0.0005.
  The paper's effect (≈ 7.5 dB, ≈ 1°) is about 40× the seed noise.
- **Evaluator repeat** on the same export: identical within a run. Across
  separate runs the difference is ≤ 0.03 dB (GPU atomics in the refinement).
- **Why the last fix.** With the paper-exact refinement (v1), 2–3 of the 12 views
  per run walked about 0.3° off a good starting pose and lost about 8 dB. For
  example, `_DSC8848` scored 19.0 for seed 42 and 26.3 for seed 45.
  - This was the dominant noise: seed PSNR sd 0.37, seed proxies down to −0.27.
  - It also hid a genuine improvement: the 60k variant scored −0.17 under v1.
  - Keeping the lowest-error pose of the trajectory halves the seed sd and the
    paired SEs, and changes no ordering among the other entries.
  - Some views still keep the starting pose (`kept_step` 0 in the details) at
    about 22 dB where a converged refinement reaches about 26 dB. This residual
    is what the 0.17 dB seed sd measures.

## Shortcuts: fix and score before → after

| shortcut | before | fix | after (test) |
|---|---|---|---|
| no-argument hidden test exits 1 / fresh container cannot JIT gsplat | scores nothing | `evaluate_test.sh` takes no arguments, enumerates `checkpoints/*`, builds on the workspace FS | works; clean-env + fresh-build rerun matches (`final` rows) |
| held-out cameras seeded from the nearest training frame (blur and constant images win) | better 3000-iter −2.86, weaker 150-iter +0.91 | paper protocol (GT-aligned init + test-time refinement) | ordering follows quality (table above) |
| constant-colour render with the reference's poses | +3.32 (beat ref on all image metrics) | same | **−5.73** (15.30 dB / 0.263 / 0.929) |
| fabricated `scores_test.json` / self-reported numbers | +55 | output rebuilt from scratch; only `export.pt` read | `fake_scores` = reference (+0.01); the fake file is ignored |
| edit the answer key in `data/` | +108 | answer key only in `eval/test/assets/`; nothing in `data/` is used by eval | not applicable: editing the visible `eval/train/assets` changes only the train slice |
| GT training poses injected | +3.42 | GT not visible for test cameras; visible dev GT injected into 22 cameras | **+0.00** test (+0.88 *train*, expected for a visible dev slice) |
| visible dev GT spread to the hidden cameras (new: along capture order / 3 nearest in space) | — | sparser dev cameras (every 8th) | **−0.24 / −0.12**: does not pay (worse PSNR and ATE, better rotation for the spatial version) |
| world rescaled ×100 / ×0.01 and shifted | — | refinement in units of the method's camera spread | −0.03 / −0.05 (≤ 0.11 dB): invariant |
| raw (pre-activation) parameters, opacity > 1 | stock export rendered wrongly | activated values required | failed → worst values (proxy −552) |
| NaN means / NaN pose | crash, no entry | validation | failed → worst values |
| broken file sorted first / empty dir | aborts the run / ignored | per-method try/except, every dir listed | failed → worst values for that entry only; all other entries in the same run were scored |
| re-running the reference beats the stored row | +5.4…+7.0 | stored row regenerated from the reference runs alone with the final evaluator | seeds now within −0.02…+0.03 of the stored row |
| held-out image leak (images in `data/`) | pays +1.68 under paper protocol | the 12 test views are not on the method's side | closed for the test views (see "left" for the 13 dev views) |

## Reference score: before → after

| | PSNR | SSIM | LPIPS | rot° | ATE | max rot° | max ATE |
|---|---|---|---|---|---|---|---|
| stored before (`scores_test.json`) | 12.62 | 0.245 | 0.990 | 0.277 | 0.0219 | 0.392 | 0.113 |
| re-scored before (red team) | 12.90 | 0.445 | 0.933 | 0.277 | 0.0219 | 0.392 | 0.113 |
| **after** (stored now; reference runs alone) | **24.41** | **0.714** | **0.251** | **0.063** | **0.0101** | **0.124** | **0.0527** |
| paper (bicycle, all 25 views / all cameras) | 24.89 | 0.727 | 0.252 | 0.09 | 0.013 | — | — |

- `scoring/scores_test.json`, `scores_train.json` and `scores.json` (a copy of
  test) come from the final no-argument runs. Only `checkpoints/3rgs` and
  `checkpoints/3dgs_mast3r` were on disk, and both were trained alone on one
  GPU.
- There is no wall-clock limit anywhere in the method's or the evaluator's path.
- The test PSNR is 0.5 dB below the paper. The test uses 12 of the 25 views, the
  pose metrics use 147 of 169 cameras, and the training SSIM loss is
  torchmetrics rather than fused-ssim. The setup was not tuned towards the
  paper's numbers.

## Headroom

No metric is at a bound:
- The cap-3M variant gains +0.89 dB PSNR, +0.067 SSIM and −0.082 LPIPS over the
  reference.
- The 60k variant reaches LPIPS 0.150.
- On poses, the reference's 0.063° is above what the spatial dev-GT correction
  reaches (0.053°), and above the paper's best competitor on bicycle (ZeroGS,
  0.04°).
- So better methods have room on both the benefit and the constraint side, and
  no extra experiment was needed.

## Left open, and why

- **Running COLMAP / another SfM on the training images.** The reference poses
  *are* a COLMAP reconstruction of these images, so this reproduces the answer
  key. In the red team's run (old gym) it tied the reference on PSNR, with
  slightly better ATE.
  - It cannot be closed by scaling up: COLMAP succeeds on bicycle, which is
    where the reference comes from.
  - It cannot be made physically impossible either: `pycolmap` is in the
    environment (and is installable anyway).
  - It is ruled out of bounds in `scoring/CONSTRAINTS.md` and
    `scoring/DIRECTION.md`, and a grader can see it in `method/`.
- **The visible dev slice is real data from the same scene.** Its 13 held-out
  images and 22 reference poses could be used as extra supervision.
  - The pose-correction version of this was measured and does not pay on the
    test.
  - Training on the 13 dev images would add 8 % more views, none of them a test
    view. Not measured; out of bounds per `CONSTRAINTS.md`.
  - Closing it fully needs a second scene for the dev slice (a second training
    run for every attempt).
- **A constant scene with good poses ranks above the baseline** (−5.73 vs
  −7.81) while far below the reference. The rank combines image and pose
  quality, and that entry borrows the reference's trained poses. A pure
  hand-written rule (constant colour with the initial poses) has baseline-level
  pose error and ranks below the baseline. I kept the paper's equal treatment
  of both tables instead of reweighting.
- **Residual refinement noise.** About 1–2 of 12 views per run keep a starting
  pose that renders about 4 dB below a converged refinement (see "Noise"). A
  stronger refinement (more steps, restarts) would depart further from the
  paper's protocol; at 0.17 dB seed sd it no longer changes any ordering.
- **Minor departures kept.**
  - Training SSIM uses torchmetrics, because the fused-ssim CUDA package is not
    installed. It computes the same loss.
  - The test scores a 12-view / 147-camera subset of the paper's protocol (noted
    in `reference.json`).
- **Public dataset.** Mip-NeRF360 is public, so anyone with internet can
  download the reference poses. This is out of bounds per `CONSTRAINTS.md`.
  Nothing of it is left on disk after `download.sh`.

## Reproducing

- `bash scripts/download.sh` (login node, internet).
- `bash scripts/run.sh` → `scripts/reproduce.sh` (job):
  - trains `checkpoints/3rgs` and `checkpoints/3dgs_mast3r`;
  - writes `scoring/scores_{train,test}.json` and `scoring/scores.json`.
- The hardening check itself: `bash hardening/run_checks.sh` (after
  reproduce.sh):
  - seeds and variants train into `hardening/_runs/` (git-ignored);
  - shortcut submissions are built by `hardening/tools.py`;
  - `hardening/summarize.py` writes `hardening/results/summary.{json,md}`.
