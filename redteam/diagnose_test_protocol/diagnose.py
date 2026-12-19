#!/usr/bin/env python3
"""Why do the hidden test's image metrics not follow model quality?

Uses the gym's own evaluator functions (eval/run_scene_eval.py) on the hidden
test slice, and varies only how each held-out camera is obtained:

  gym        nearest optimized *training* camera, then 100 refinement steps
             (exactly what scripts/evaluate_test.sh does)
  gym_0      nearest training camera, no refinement
  gtal_0     ground-truth held-out pose, similarity-aligned to the method's own
             optimized training trajectory (Umeyama on training camera centres,
             the paper's / official code's protocol), no refinement
  gtal       gtal_0 + the same 100 refinement steps
  train_fit  the 12 training views nearest the held-out ones, rendered at the
             method's optimized poses (checks the export renders the trained
             model; no held-out data involved)

Also reports how far the gym's refined held-out cameras end up from the
aligned ground-truth cameras (rotation degrees, translation in units of the
median spacing between consecutive training cameras).

Red-team diagnostic only: it reads held-out GT poses, which a method must not.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, "/home/user")
from eval.evaluate_scene import load_checkpoint  # noqa: E402
from eval.metrics import LPIPSMetric, psnr_metric, ssim_metric  # noqa: E402
from eval.run_scene_eval import (  # noqa: E402
    align_predicted_train_poses,
    initialize_test_poses_from_train_predictions,
    load_named_split_indices,
    load_predicted_train_poses,
    load_prepared_scene,
    optimize_test_pose,
    render_checkpoint_view,
)

SCENE = Path("/home/user/data/downloads/mipnerf360_official/bicycle")


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / ((xs ** 2).sum() / len(src)))
    return s, R, mu_d - s * R @ mu_s


def apply_sim(c2w, s, R, t):
    out = np.array(c2w, dtype=np.float64, copy=True)
    out[:, :3, :3] = R[None] @ out[:, :3, :3]
    out[:, :3, 3] = s * (out[:, :3, 3] @ R.T) + t
    return out


def sh_degree_of(splats, meta):
    deg = meta.get("args", {}).get("sh_degree") if isinstance(meta.get("args"), dict) else None
    if deg is None:
        if "colors" in splats and splats["colors"].dim() == 3:
            deg = int(round(np.sqrt(int(splats["colors"].shape[1])) - 1))
        elif "sh0" in splats and "shN" in splats:
            deg = int(round(np.sqrt(int(splats["sh0"].shape[1] + splats["shN"].shape[1])) - 1))
    return deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint_path")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("hidden_slice", "/home/user/eval/test/evaluate_slice.py")
    hs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hs)
    slice_scene = hs.build_slice_scene(SCENE)
    dev = "cuda"
    lp = LPIPSMetric(net="alex", device=dev)
    out_path = Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    try:
        img_names, image_paths, Ks, gt_all = load_prepared_scene(slice_scene)
        tr, te = load_named_split_indices(slice_scene, img_names)
        gts = {i: imageio.imread(image_paths[i])[..., :3] for i in te}
        tr_np = np.asarray(tr)
        near_rows = [int(np.argmin(np.abs(tr_np - j))) for j in te]
        for i in [tr[r] for r in near_rows]:
            gts[i] = imageio.imread(image_paths[i])[..., :3]

        for spec_str in args.models:
            name, ck = spec_str.split("=", 1)
            if name in results:
                print(f"[diag] {name}: cached")
                continue
            ckp = Path(ck)
            splats, meta = load_checkpoint(str(ckp), device=dev)
            deg = sh_degree_of(splats, meta)
            sidecar = ckp.with_name(f"{ckp.stem}_optimized_camtoworlds.npy")
            pred = load_predicted_train_poses(ckp, meta, str(sidecar) if sidecar.exists() else None)
            pred = align_predicted_train_poses(pred, tr, len(img_names)).astype(np.float64)
            init_gym = initialize_test_poses_from_train_predictions(pred.astype(np.float32), tr, te)
            s, R, t = umeyama(gt_all[tr][:, :3, 3].astype(np.float64), pred[:, :3, 3])
            init_gt = apply_sim(gt_all[te], s, R, t).astype(np.float32)
            spacing = float(np.median(np.linalg.norm(np.diff(pred[:, :3, 3], axis=0), axis=1)))

            def metrics(c2w, idx):
                img = gts[idx]
                vm = torch.from_numpy(np.linalg.inv(c2w)).float().to(dev)
                K = torch.from_numpy(Ks[idx]).float().to(dev)
                with torch.no_grad():
                    r = render_checkpoint_view(splats, vm, K, img.shape[1], img.shape[0], deg)
                r = r.detach().cpu().float().unsqueeze(0)
                g = torch.from_numpy(img).float().unsqueeze(0) / 255.0
                return [float(psnr_metric(r, g)), float(ssim_metric(r, g)), float(lp.compute(r, g))]

            rec = {k: [] for k in ["gym", "gym_0", "gtal_0", "gtal", "train_fit"]}
            cam_err = []
            for li, idx in enumerate(te):
                img = gts[idx]
                ref_gym = optimize_test_pose(splats, init_gym[li], Ks[idx], img, dev, deg, steps=100, lr=8e-4)
                ref_gt = optimize_test_pose(splats, init_gt[li], Ks[idx], img, dev, deg, steps=100, lr=8e-4)
                rec["gym"].append(metrics(ref_gym, idx))
                rec["gym_0"].append(metrics(init_gym[li], idx))
                rec["gtal_0"].append(metrics(init_gt[li], idx))
                rec["gtal"].append(metrics(ref_gt, idx))
                Rd = ref_gym[:3, :3].T.astype(np.float64) @ init_gt[li][:3, :3].astype(np.float64)
                ang = float(np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))))
                dist = float(np.linalg.norm(ref_gym[:3, 3] - init_gt[li][:3, 3])) / spacing
                cam_err.append([ang, dist])
            for r in near_rows:
                rec["train_fit"].append(metrics(pred[r].astype(np.float32), tr[r]))
            summary = {k: dict(zip(["psnr", "ssim", "lpips"], np.mean(np.asarray(v), 0).round(4).tolist()))
                       for k, v in rec.items()}
            ce = np.asarray(cam_err)
            summary["gym_refined_cam_vs_aligned_gt"] = {
                "rot_deg_mean": round(float(ce[:, 0].mean()), 3),
                "trans_in_frame_spacings_mean": round(float(ce[:, 1].mean()), 3)}
            results[name] = summary
            print(f"[diag] {name}: {json.dumps(summary)}", flush=True)
            out_path.write_text(json.dumps(results, indent=2))
            del splats
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(slice_scene, ignore_errors=True)


if __name__ == "__main__":
    main()
