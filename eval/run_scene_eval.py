#!/usr/bin/env python3
"""Evaluate a 3R-GS or baseline checkpoint on a prepared scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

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


def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    a1 = rot_6d[..., :3]
    a2 = rot_6d[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def align_test_pose_initialization(
    pred_train_camtoworlds: np.ndarray,
    gt_train_camtoworlds: np.ndarray,
    gt_test_camtoworlds: np.ndarray,
) -> np.ndarray:
    """Align GT test poses into the method's train-pose frame via similarity transform.

    This mirrors the paper/official code path more closely than directly evaluating the
    raw saved test poses: the train cameras define the predicted scene frame, and test
    cameras are initialized by aligning ground-truth test poses into that frame.
    """
    src = gt_train_camtoworlds[:, :3, 3]
    dst = pred_train_camtoworlds[:, :3, 3]

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    cov = src_centered.T @ dst_centered / max(len(src), 1)
    U, S, Vt = np.linalg.svd(cov)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    src_var = np.mean(np.sum(src_centered ** 2, axis=1))
    scale = float(S.sum() / max(src_var, 1e-8))
    t = dst_mean - scale * (R @ src_mean)

    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = (scale * R).astype(np.float32)
    transform[:3, 3] = t.astype(np.float32)

    aligned = np.einsum("ij,bjk->bik", transform, gt_test_camtoworlds)
    return aligned.astype(np.float32)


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


def optimize_test_pose(
    splats: dict,
    init_camtoworld: np.ndarray,
    K: np.ndarray,
    gt_image: np.ndarray,
    device: str,
    steps: int = 100,
    lr: float = 8e-4,
) -> np.ndarray:
    """Optimize a single test camera pose with frozen Gaussians.

    This follows the paper's test-time pose refinement protocol in spirit:
    keep the scene fixed, optimize only the camera pose against the target image.
    """
    if steps <= 0:
        return init_camtoworld

    init_pose = torch.from_numpy(init_camtoworld).float().to(device)
    K_t = torch.from_numpy(K).float().to(device)
    gt_t = torch.from_numpy(gt_image[..., :3]).float().to(device) / 255.0

    pose_delta = torch.nn.Parameter(torch.zeros(9, device=device))
    identity_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device)
    optimizer = torch.optim.Adam([pose_delta], lr=lr)

    height, width = gt_image.shape[:2]

    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)

        dx = pose_delta[:3]
        drot = pose_delta[3:] + identity_6d
        rot = rotation_6d_to_matrix(drot.unsqueeze(0)).squeeze(0)

        transform = torch.eye(4, device=device)
        transform[:3, :3] = rot
        transform[:3, 3] = dx
        camtoworld = init_pose @ transform
        viewmat = torch.linalg.inv(camtoworld)

        rendered = render_checkpoint_view(
            splats=splats,
            viewmat=viewmat,
            K=K_t,
            width=width,
            height=height,
        )

        loss = F.l1_loss(rendered, gt_t)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        dx = pose_delta[:3]
        drot = pose_delta[3:] + identity_6d
        rot = rotation_6d_to_matrix(drot.unsqueeze(0)).squeeze(0)
        transform = torch.eye(4, device=device)
        transform[:3, :3] = rot
        transform[:3, 3] = dx
        optimized = init_pose @ transform
    return optimized.detach().cpu().numpy().astype(np.float32)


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
    parser.add_argument("--pose_refine_steps", default=100, type=int)
    parser.add_argument("--pose_refine_lr", default=8e-4, type=float)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    scene_dir = Path(args.scene_dir)
    output_path = Path(args.output_json)

    img_names, image_paths, Ks, gt_camtoworlds = load_prepared_scene(scene_dir)
    train_indices, test_indices = split_indices(len(img_names), tuple(args.train_split))
    if not test_indices:
        raise ValueError("No test indices found for evaluation.")

    splats, checkpoint_meta = load_checkpoint(args.checkpoint, device=device)
    if "optimized_camtoworlds" in checkpoint_meta:
        pred_camtoworlds = checkpoint_meta["optimized_camtoworlds"]
    else:
        raise ValueError("Checkpoint does not contain optimized_camtoworlds.")
    if isinstance(pred_camtoworlds, torch.Tensor):
        pred_camtoworlds = pred_camtoworlds.detach().cpu().numpy()

    pred_test_init = align_test_pose_initialization(
        pred_train_camtoworlds=pred_camtoworlds[train_indices],
        gt_train_camtoworlds=gt_camtoworlds[train_indices],
        gt_test_camtoworlds=gt_camtoworlds[test_indices],
    )

    psnr_values = []
    ssim_values = []
    lpips_values = []
    lpips_metric = LPIPSMetric(net=args.lpips_net, device=device)
    refined_test_poses = []
    for local_test_idx, idx in enumerate(test_indices):
        gt_image = imageio.imread(image_paths[idx])
        if gt_image.ndim == 3 and gt_image.shape[-1] == 4:
            gt_image = gt_image[..., :3]
        width = int(gt_image.shape[1])
        height = int(gt_image.shape[0])

        pred_test_c2w = optimize_test_pose(
            splats=splats,
            init_camtoworld=pred_test_init[local_test_idx],
            K=Ks[idx],
            gt_image=gt_image,
            device=device,
            steps=args.pose_refine_steps,
            lr=args.pose_refine_lr,
        )
        refined_test_poses.append(pred_test_c2w)

        pred_viewmat = torch.from_numpy(np.linalg.inv(pred_test_c2w)).float().to(device)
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
        lpips_values.append(float(lpips_metric(rendered_cpu, gt_tensor)))

    pose_metrics = compute_pose_metrics(
        pred_camtoworlds[train_indices],
        gt_camtoworlds[train_indices],
        scale_aligned=True,
    )
    result = {
        "avg_psnr": float(np.mean(psnr_values)),
        "avg_ssim": float(np.mean(ssim_values)),
        "avg_lpips": float(np.mean(lpips_values)),
        "avg_rot_error": float(pose_metrics["rotation_error_avg"]),
        "avg_ate_m": float(pose_metrics["ate_rmse"]),
        "num_gaussians": int(checkpoint_meta.get("num_gaussians", len(splats["means"]))),
        "num_pose_views": len(train_indices),
        "num_test_views": len(test_indices),
    }

    merge_scores(output_path, args.experiment_name, args.method_name, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
