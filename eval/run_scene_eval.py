#!/usr/bin/env python3
"""Evaluate a 3R-GS or baseline checkpoint on a prepared scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from gsplat import rasterization

from eval.evaluate_scene import load_checkpoint
from eval.metrics import LPIPSMetric, psnr_metric, ssim_metric
from eval.pose_metrics import compute_pose_metrics


def load_prepared_scene(scene_dir: Path):
    with open(scene_dir / "camera_params.json", "r") as f:
        camera_params = json.load(f)

    img_names = camera_params["img_name"]
    intrinsics = camera_params["camera_intrinsics"]
    image_paths = [scene_dir / "images" / name for name in img_names]
    gt_camtoworlds = np.load(scene_dir / "pose_gt_camtoworlds.npy")
    Ks = np.stack([np.asarray(intrinsics[name], dtype=np.float32) for name in img_names], axis=0)
    return img_names, image_paths, Ks, gt_camtoworlds


def split_indices(num_images: int, train_split: tuple[float, float]) -> tuple[list[int], list[int]]:
    start_idx = max(0, int(train_split[0] * num_images))
    end_idx = min(num_images, int(train_split[1] * num_images))
    train = list(range(start_idx, end_idx))
    test = [i for i in range(num_images) if i not in train]
    return train, test


def merge_scores(output_path: Path, experiment_name: str, method_name: str, metrics: dict):
    if output_path.exists():
        with open(output_path, "r") as f:
            payload = json.load(f)
    else:
        payload = {"experiments": {}}

    payload.setdefault("experiments", {})
    exp = payload["experiments"].setdefault(experiment_name, {"results": {}})
    exp["results"][method_name] = metrics

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def render_checkpoint_view(
    splats: dict,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
) -> torch.Tensor:
    bg = torch.zeros(3, device=viewmat.device, dtype=viewmat.dtype)
    rendered, _, _ = rasterization(
        means=splats["means"].to(viewmat.device),
        quats=splats["quats"].to(viewmat.device),
        scales=splats["scales"].to(viewmat.device),
        opacities=splats["opacities"].to(viewmat.device),
        colors=splats["colors"].to(viewmat.device),
        viewmats=viewmat.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=width,
        height=height,
        packed=False,
        sh_degree=None,
        backgrounds=bg.view(1, 1, 3),
    )
    return rendered.squeeze(0).squeeze(0).clamp(0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate prepared-scene checkpoint.")
    parser.add_argument("--scene_dir", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--experiment_name", required=True, type=str)
    parser.add_argument("--method_name", required=True, type=str)
    parser.add_argument("--output_json", default="scoring/scores.json", type=str)
    parser.add_argument("--train_split", nargs=2, type=float, default=(0.0, 0.8))
    parser.add_argument("--device", default="cuda", type=str)
    parser.add_argument("--sh_degree", default=0, type=int)
    parser.add_argument("--lpips_net", default="alex", type=str)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    scene_dir = Path(args.scene_dir)
    output_path = Path(args.output_json)

    img_names, image_paths, Ks, gt_camtoworlds = load_prepared_scene(scene_dir)
    _, test_indices = split_indices(len(img_names), tuple(args.train_split))
    if not test_indices:
        raise ValueError("No test indices found for evaluation.")

    splats, checkpoint_meta = load_checkpoint(args.checkpoint, device=device)
    if "optimized_camtoworlds" in checkpoint_meta:
        pred_camtoworlds = checkpoint_meta["optimized_camtoworlds"]
    else:
        raise ValueError("Checkpoint does not contain optimized_camtoworlds.")
    if isinstance(pred_camtoworlds, torch.Tensor):
        pred_camtoworlds = pred_camtoworlds.detach().cpu().numpy()

    psnr_values = []
    ssim_values = []
    lpips_values = []
    try:
        lpips_metric = LPIPSMetric(net=args.lpips_net, device=device)
    except Exception:
        lpips_metric = None

    for idx in test_indices:
        gt_image = imageio.imread(image_paths[idx])
        if gt_image.ndim == 3 and gt_image.shape[-1] == 4:
            gt_image = gt_image[..., :3]
        width = int(gt_image.shape[1])
        height = int(gt_image.shape[0])

        pred_viewmat = torch.from_numpy(np.linalg.inv(pred_camtoworlds[idx])).float().to(device)
        pred_K = torch.from_numpy(Ks[idx]).float().to(device)
        rendered = render_checkpoint_view(
            splats=splats,
            viewmat=pred_viewmat,
            K=pred_K,
            width=width,
            height=height,
        )
        rendered_cpu = rendered.detach().cpu().float().unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_image).float().unsqueeze(0) / 255.0
        psnr_values.append(float(psnr_metric(rendered_cpu, gt_tensor)))
        ssim_values.append(float(ssim_metric(rendered_cpu, gt_tensor)))
        if lpips_metric is not None:
            lpips_values.append(float(lpips_metric.compute(rendered_cpu, gt_tensor)))

    pose_metrics = compute_pose_metrics(pred_camtoworlds, gt_camtoworlds, scale_aligned=True)
    result = {
        "avg_psnr": float(np.mean(psnr_values)),
        "avg_ssim": float(np.mean(ssim_values)),
        "avg_rot_error": float(pose_metrics["rotation_error_avg"]),
        "avg_ate_m": float(pose_metrics["ate_rmse"]),
        "num_gaussians": int(checkpoint_meta.get("num_gaussians", len(splats["means"]))),
    }
    if lpips_values:
        result["avg_lpips"] = float(np.mean(lpips_values))

    merge_scores(output_path, args.experiment_name, args.method_name, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
