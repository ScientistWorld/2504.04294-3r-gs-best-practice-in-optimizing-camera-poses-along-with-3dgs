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
import pycolmap

from gsplat import rasterization

from eval.evaluate_scene import load_checkpoint
from eval.metrics import LPIPSMetric, psnr_metric, ssim_metric
from eval.pose_metrics import compute_pose_metrics


def load_colmap_camera_matrix(colmap_dir: Path, factor: int) -> np.ndarray:
    if hasattr(pycolmap, "SceneManager"):
        manager = pycolmap.SceneManager(str(colmap_dir))
        manager.load_cameras()
        cameras = manager.cameras
    else:
        cameras = pycolmap.Reconstruction(str(colmap_dir)).cameras

    camera_id = min(cameras.keys())
    cam = cameras[camera_id]
    params = np.asarray(cam.params, dtype=np.float64)
    focal_idxs = list(cam.focal_length_idxs())
    principal_idxs = list(cam.principal_point_idxs())
    fx = params[focal_idxs[0]]
    fy = params[focal_idxs[-1]]
    cx = params[principal_idxs[0]]
    cy = params[principal_idxs[-1]]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    K[:2, :] /= float(factor)
    return K


def load_official_scene(scene_dir: Path):
    images_dir = scene_dir / "images"
    if not images_dir.exists():
        raise FileNotFoundError(f"Missing official scene images directory: {images_dir}")

    image_files = sorted(path.name for path in images_dir.iterdir() if path.is_file())
    if not image_files:
        raise FileNotFoundError(f"No images found in {images_dir}")
    image_ext = Path(image_files[0]).suffix

    with open(scene_dir / "images_train.txt", "r") as f:
        train_stems = [line.strip() for line in f if line.strip()]
    with open(scene_dir / "images_test.txt", "r") as f:
        test_stems = [line.strip() for line in f if line.strip()]

    intrinsics_train = np.load(scene_dir / "mast3r" / "camera_intrinsics.npy").astype(np.float32)
    camtoworlds_train_gt = np.load(scene_dir / "pose_gt_train.npy").astype(np.float32)
    camtoworlds_test_gt = np.load(scene_dir / "pose_gt_test.npy").astype(np.float32)

    filelist = [f"{stem}{image_ext}" for stem in train_stems + test_stems]
    inds = np.argsort(filelist)
    img_names = [filelist[i] for i in inds]
    image_paths = [images_dir / name for name in img_names]

    gt_camtoworlds = np.concatenate([camtoworlds_train_gt, camtoworlds_test_gt], axis=0)[inds]

    colmap_dir = scene_dir / "sparse" / "0"
    if not colmap_dir.exists():
        colmap_dir = scene_dir / "sparse"
    if not colmap_dir.exists():
        raise FileNotFoundError(f"Missing COLMAP sparse directory under {scene_dir}")
    K = load_colmap_camera_matrix(colmap_dir, factor=1)
    Ks = np.repeat(K[None, ...], len(img_names), axis=0).astype(np.float32)

    if len(train_stems) != len(intrinsics_train):
        raise ValueError(
            f"Official scene intrinsics count mismatch: {len(intrinsics_train)} intrinsics "
            f"for {len(train_stems)} train images."
        )

    return img_names, image_paths, Ks, gt_camtoworlds


def load_prepared_scene(scene_dir: Path):
    camera_params_path = scene_dir / "camera_params.json"
    if not camera_params_path.exists():
        return load_official_scene(scene_dir)

    with open(camera_params_path, "r") as f:
        camera_params = json.load(f)

    img_names = camera_params["img_name"]
    intrinsics = camera_params["camera_intrinsics"]
    image_paths = [scene_dir / "images" / name for name in img_names]
    gt_camtoworlds = np.load(scene_dir / "pose_gt_camtoworlds.npy")
    Ks = np.stack([np.asarray(intrinsics[name], dtype=np.float32) for name in img_names], axis=0)
    return img_names, image_paths, Ks, gt_camtoworlds


def load_named_split_indices(scene_dir: Path, img_names: list[str]) -> tuple[list[int], list[int]] | None:
    train_path = scene_dir / "images_train.txt"
    test_path = scene_dir / "images_test.txt"
    if not train_path.exists() or not test_path.exists():
        return None

    name_to_idx = {name: idx for idx, name in enumerate(img_names)}
    stem_to_idx = {Path(name).stem: idx for idx, name in enumerate(img_names)}

    def _read_indices(path: Path) -> list[int]:
        indices = []
        with open(path, "r") as f:
            for raw in f:
                name = raw.strip()
                if not name:
                    continue
                if name not in name_to_idx and name not in stem_to_idx:
                    raise ValueError(f"Split file {path} references unknown image '{name}'.")
                indices.append(name_to_idx.get(name, stem_to_idx[name]))
        return indices

    train_indices = _read_indices(train_path)
    test_indices = _read_indices(test_path)
    if not train_indices or not test_indices:
        raise ValueError(f"Explicit split files in {scene_dir} must define both train and test images.")
    return train_indices, test_indices


def load_predicted_train_poses(
    checkpoint_path: Path,
    checkpoint_meta: dict,
    explicit_path: str | None = None,
) -> np.ndarray:
    """Load predicted train poses from an explicit artifact or checkpoint metadata."""
    candidate_paths = []
    if explicit_path:
        candidate_paths.append(Path(explicit_path))

    stem = checkpoint_path.stem
    candidate_paths.extend(
        [
            checkpoint_path.with_name(f"{stem}_optimized_camtoworlds.npy"),
            checkpoint_path.with_name("checkpoint_latest_optimized_camtoworlds.npy"),
            checkpoint_path.parent / "optimized_camtoworlds.npy",
            checkpoint_path.parent / "predicted_train_camtoworlds.npy",
        ]
    )

    if "optimized_camtoworlds" in checkpoint_meta:
        pred = checkpoint_meta["optimized_camtoworlds"]
    elif "optimized_viewmats" in checkpoint_meta:
        pred = np.linalg.inv(checkpoint_meta["optimized_viewmats"])
    else:
        pred = None

    if pred is not None:
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        return np.asarray(pred, dtype=np.float32)

    for candidate in candidate_paths:
        if candidate.exists():
            return np.load(candidate).astype(np.float32)

    raise ValueError(
        "No predicted train poses found. Pass --pred_train_poses or save a sidecar "
        "pose artifact next to the checkpoint."
    )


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


def initialize_test_poses_from_train_predictions(
    pred_train_camtoworlds: np.ndarray,
    train_indices: list[int],
    test_indices: list[int],
) -> np.ndarray:
    """Seed each held-out pose from the nearest optimized training camera.

    Evaluation must not read held-out ground-truth poses. The prepared scenes are
    ordered video frames, so the closest training-frame index is the least-assumptive
    initialization available from the optimized training trajectory alone.
    """
    if len(pred_train_camtoworlds) != len(train_indices):
        raise ValueError("pred_train_camtoworlds and train_indices must have the same length.")

    init_poses = []
    train_indices_np = np.asarray(train_indices, dtype=np.int64)
    for test_idx in test_indices:
        nearest_local_idx = int(np.argmin(np.abs(train_indices_np - test_idx)))
        init_poses.append(pred_train_camtoworlds[nearest_local_idx])
    return np.asarray(init_poses, dtype=np.float32)


def align_predicted_train_poses(
    pred_camtoworlds: np.ndarray,
    train_indices: list[int],
    total_num_images: int,
) -> np.ndarray:
    """Normalize predicted train poses to the explicit train split ordering.

    Sidecar pose exports may contain either:
    - only the optimized train views, in train-split order, or
    - a full per-image array aligned to the dataset ordering.
    """
    pred_camtoworlds = np.asarray(pred_camtoworlds, dtype=np.float32)
    if len(pred_camtoworlds) == len(train_indices):
        return pred_camtoworlds
    if len(pred_camtoworlds) == total_num_images:
        return pred_camtoworlds[train_indices]
    raise ValueError(
        "Predicted train poses must have either the train-split length "
        f"({len(train_indices)}) or the full dataset length ({total_num_images}), "
        f"but got {len(pred_camtoworlds)}."
    )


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
    sh_degree: int | None,
) -> torch.Tensor:
    bg = torch.zeros(3, device=viewmat.device, dtype=viewmat.dtype)
    if "colors" in splats:
        colors = splats["colors"].to(viewmat.device)
    elif "sh0" in splats and "shN" in splats:
        colors = torch.cat(
            [splats["sh0"].to(viewmat.device), splats["shN"].to(viewmat.device)],
            dim=1,
        )
    else:
        raise KeyError("Checkpoint splats must contain either 'colors' or ('sh0', 'shN').")
    rendered, _, _ = rasterization(
        means=splats["means"].to(viewmat.device),
        quats=splats["quats"].to(viewmat.device),
        scales=splats["scales"].to(viewmat.device),
        opacities=splats["opacities"].to(viewmat.device),
        colors=colors,
        viewmats=viewmat.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=width,
        height=height,
        packed=False,
        sh_degree=sh_degree,
        # gsplat expects backgrounds shaped like [..., C, channels].
        backgrounds=bg.view(1, 3),
    )
    return rendered.squeeze(0).squeeze(0).clamp(0.0, 1.0)


def optimize_test_pose(
    splats: dict,
    init_camtoworld: np.ndarray,
    K: np.ndarray,
    gt_image: np.ndarray,
    device: str,
    sh_degree: int | None,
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
            sh_degree=sh_degree,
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
    parser.add_argument("--pred_train_poses", default=None, type=str)
    args = parser.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    scene_dir = Path(args.scene_dir)
    output_path = Path(args.output_json)

    img_names, image_paths, Ks, gt_camtoworlds = load_prepared_scene(scene_dir)
    named_split = load_named_split_indices(scene_dir, img_names)
    if named_split is not None:
        train_indices, test_indices = named_split
    else:
        train_indices, test_indices = split_indices(len(img_names), tuple(args.train_split))
    if not test_indices:
        raise ValueError("No test indices found for evaluation.")

    splats, checkpoint_meta = load_checkpoint(args.checkpoint, device=device)
    checkpoint_args = checkpoint_meta.get("args", {})
    checkpoint_sh_degree = checkpoint_args.get("sh_degree")
    if checkpoint_sh_degree is None:
        if "colors" in splats and splats["colors"].dim() == 3:
            num_bases = int(splats["colors"].shape[1])
            checkpoint_sh_degree = int(round(np.sqrt(num_bases) - 1))
        elif "sh0" in splats and "shN" in splats:
            num_bases = int(splats["sh0"].shape[1] + splats["shN"].shape[1])
            checkpoint_sh_degree = int(round(np.sqrt(num_bases) - 1))
    sh_degree = checkpoint_sh_degree

    pred_camtoworlds = load_predicted_train_poses(
        checkpoint_path=Path(args.checkpoint),
        checkpoint_meta=checkpoint_meta,
        explicit_path=args.pred_train_poses,
    )
    pred_train_camtoworlds = align_predicted_train_poses(
        pred_camtoworlds=pred_camtoworlds,
        train_indices=train_indices,
        total_num_images=len(img_names),
    )

    pred_test_init = initialize_test_poses_from_train_predictions(
        pred_train_camtoworlds=pred_train_camtoworlds,
        train_indices=train_indices,
        test_indices=test_indices,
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
            sh_degree=sh_degree,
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
            sh_degree=sh_degree,
        )
        rendered_cpu = rendered.detach().cpu().float().unsqueeze(0)
        gt_tensor = torch.from_numpy(gt_image).float().unsqueeze(0) / 255.0
        psnr_values.append(float(psnr_metric(rendered_cpu, gt_tensor)))
        ssim_values.append(float(ssim_metric(rendered_cpu, gt_tensor)))
        lpips_values.append(float(lpips_metric.compute(rendered_cpu, gt_tensor)))

    pose_metrics = compute_pose_metrics(
        pred_train_camtoworlds,
        gt_camtoworlds[train_indices],
        scale_aligned=True,
        pose_convention="c2w",
    )
    slice_pose_metrics = compute_pose_metrics(
        np.stack(refined_test_poses, axis=0),
        gt_camtoworlds[test_indices],
        scale_aligned=True,
        pose_convention="c2w",
    )
    result = {
        "avg_psnr": float(np.mean(psnr_values)),
        "avg_ssim": float(np.mean(ssim_values)),
        "avg_lpips": float(np.mean(lpips_values)),
        "avg_rot_error": float(pose_metrics["rotation_error_avg"]),
        "avg_ate_m": float(pose_metrics["ate_rmse"]),
        "max_rot_error": float(pose_metrics["rotation_error_max"]),
        "max_ate_m": float(pose_metrics["ate_max"]),
        "slice_avg_rot_error": float(slice_pose_metrics["rotation_error_avg"]),
        "slice_avg_ate_m": float(slice_pose_metrics["ate_rmse"]),
        "slice_max_rot_error": float(slice_pose_metrics["rotation_error_max"]),
        "slice_max_ate_m": float(slice_pose_metrics["ate_max"]),
    }

    merge_scores(output_path, args.experiment_name, args.method_name, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
