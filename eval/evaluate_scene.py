# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Main evaluation script for 3D Gaussian Splatting scene evaluation.

This script loads a trained Gaussian Splatting checkpoint and evaluates:
1. Novel View Synthesis (NVS) quality: PSNR, SSIM, LPIPS
2. Camera pose accuracy (when ground truth poses are available): ATE, rotation error

Usage:
    # Evaluate NVS quality on test images
    python -m eval.evaluate_scene \\
        --checkpoint path/to/checkpoint.pth \\
        --test_images path/to/test/images \\
        --output scores.json

    # Evaluate with ground truth poses
    python -m eval.evaluate_scene \\
        --checkpoint path/to/checkpoint.pth \\
        --test_images path/to/test/images \\
        --gt_poses path/to/poses.npy \\
        --output scores.json

    # Evaluate with COLMAP-style data directory
    python -m eval.evaluate_scene \\
        --checkpoint path/to/checkpoint.pth \\
        --data_dir path/to/colmap/directory \\
        --output scores.json

    # Evaluate camera pose accuracy only (no ground truth images)
    python -m eval.evaluate_scene \\
        --checkpoint path/to/checkpoint.pth \\
        --gt_poses path/to/poses.npy \\
        --output scores.json

Checkpoint format (from simple_trainer.py):
    {
        "step": int,
        "splats": {
            "means": Tensor [N, 3],
            "scales": Tensor [N, 3] (log-scales),
            "quats": Tensor [N, 4] (unnormalized quaternions),
            "opacities": Tensor [N,] (logit-opacities),
            "sh0": Tensor [N, 1, 3] (DC spherical harmonics),
            "shN": Tensor [N, K-1, 3] (higher-order SH),
            ...
        },
        "pose_adjust": Tensor [...] (optional, for pose optimization),
        ...
    }

Supported pose matrix conventions:
    - Camera-to-world (c2w): position is in the translation column
    - World-to-camera (w2c): position = -R^T @ t
    gsplat rasterization expects world-to-camera (viewmats).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

# gsplat is installed via pip in the container
try:
    import imageio.v2 as imageio
except ImportError:
    import imageio

# gsplat imports
try:
    from gsplat import rasterization, RasterizeMode
except ImportError:
    try:
        from gsplat import rasterization
    except ImportError as e:
        print(f"Warning: Could not import gsplat: {e}")
        rasterization = None
    RasterizeMode = str

# Local imports
from eval.metrics import LPIPSMetric, compute_image_metrics, psnr_metric, ssim_metric
from eval.pose_metrics import compute_camera_ate, compute_pose_metrics, compute_rotation_error

# Constants
DEFAULT_SH_DEGREE = 3
DEFAULT_BATCH_SIZE = 1


def _normalize_splats_dict(raw_splats: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Map checkpoint-specific splat keys into the evaluator's canonical names."""
    splats = dict(raw_splats)

    if "features_dc" in splats and "sh0" not in splats:
        splats["sh0"] = splats["features_dc"]
    if "features_rest" in splats and "shN" not in splats:
        splats["shN"] = splats["features_rest"]

    if "means" not in splats and "means3d" in splats:
        splats["means"] = splats["means3d"]
    if "quats" not in splats and "rotations" in splats:
        splats["quats"] = splats["rotations"]
    if "scales" not in splats and "log_scales" in splats:
        splats["scales"] = splats["log_scales"]
    if "opacities" not in splats and "logit_opacities" in splats:
        splats["opacities"] = splats["logit_opacities"]

    return splats


def load_checkpoint(
    checkpoint_path: str,
    device: str = "cuda",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load a Gaussian Splatting checkpoint.

    Supports two checkpoint formats:
      1. gsplat format with "splats" key (splats['means'], splats['colors'], etc.)
      2. 3R-GS format with direct keys (means, colors, quats, scales, opacities)

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        device: Device to load tensors to. Default: 'cuda'.

    Returns:
        Tuple of (splats_dict, checkpoint_metadata).
            splats_dict contains keys: means, scales, quats, opacities, colors/sh0/shN
            checkpoint_metadata contains: iter_idx, and any other top-level checkpoint keys.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Support both "splats" wrapper format and direct format
    if "splats" in checkpoint:
        # gsplat format
        splats = _normalize_splats_dict(checkpoint["splats"])
        metadata = {k: v for k, v in checkpoint.items() if k != "splats"}
    else:
        # 3R-GS / direct format: top-level keys are the splats
        splats = _normalize_splats_dict({
            "means": checkpoint["means"],
            "colors": checkpoint["colors"],
            "quats": checkpoint["quats"],
            "scales": checkpoint["scales"],
            "opacities": checkpoint["opacities"],
        })
        metadata = {k: v for k, v in checkpoint.items()
                    if k not in ("means", "colors", "quats", "scales", "opacities")}

    print(f"  Step: {metadata.get('iter_idx', metadata.get('step', 'unknown'))}")
    print(f"  Number of Gaussians: {len(splats['means'])}")

    return splats, metadata


def load_test_images(
    image_dir: str,
    image_list: Optional[List[str]] = None,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Load test images from a directory.

    Args:
        image_dir: Directory containing test images.
        image_list: Optional list of specific image filenames to load.
            If None, loads all images in the directory.

    Returns:
        Tuple of (images, image_sizes):
            - images: List of images as numpy arrays [H, W, 3], uint8.
            - image_sizes: List of (width, height) tuples for each image.
    """
    if not os.path.isdir(image_dir):
        raise NotADirectoryError(f"Image directory not found: {image_dir}")

    if image_list is None:
        # Load all images, sorted for consistent ordering
        supported_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        filenames = []
        for f in os.listdir(image_dir):
            ext = os.path.splitext(f)[1].lower()
            if ext in supported_exts:
                filenames.append(f)
        filenames = sorted(filenames)
    else:
        filenames = image_list

    images = []
    image_sizes = []
    for fname in filenames:
        fpath = os.path.join(image_dir, fname)
        if not os.path.exists(fpath):
            print(f"Warning: Image not found: {fpath}")
            continue
        img = imageio.imread(fpath)
        # Handle RGBA -> RGB
        if img.ndim == 3 and img.shape[-1] == 4:
            img = img[..., :3]
        # Convert to uint8 if needed
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
        images.append(img)
        image_sizes.append((img.shape[1], img.shape[0]))  # (width, height)

    print(f"Loaded {len(images)} test images from {image_dir}")
    return images, image_sizes


def load_gt_poses(poses_path: str) -> np.ndarray:
    """Load ground truth camera poses.

    Supports:
        - .npy / .npz files: directly loaded numpy arrays
        - COLMAP images.txt format: parses camera poses from text file

    Args:
        poses_path: Path to poses file.

    Returns:
        Camera poses as numpy array of shape [N, 4, 4].
    """
    if not os.path.exists(poses_path):
        raise FileNotFoundError(f"Poses file not found: {poses_path}")

    ext = os.path.splitext(poses_path)[1].lower()

    if ext in (".npy", ".npz"):
        data = np.load(poses_path)
        if isinstance(data, np.lib.npyio.NpzFile):
            # npz file: try common keys
            for key in ("poses", "camera_poses", "camtoworlds", "w2c", "c2w"):
                if key in data.files:
                    poses = data[key]
                    break
            else:
                poses = data[data.files[0]]
        else:
            poses = data
        # Ensure [N, 4, 4]
        if poses.ndim == 2 and poses.shape == (4, 4):
            poses = poses[np.newaxis]
        return poses

    elif ext == ".txt":
        # COLMAP images.txt format
        return load_colmap_poses(poses_path)

    else:
        raise ValueError(f"Unsupported poses file format: {ext}")


def load_colmap_poses(images_txt_path: str) -> np.ndarray:
    """Parse camera poses from a COLMAP images.txt file.

    The images.txt format contains one line per image with:
    IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
    followed by keypoints.

    Args:
        images_txt_path: Path to images.txt file.

    Returns:
        Camera poses as numpy array [N, 4, 4] (camera-to-world).
    """
    poses = []
    with open(images_txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 10:
                continue
            try:
                # Parse quaternion and translation
                qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            except (ValueError, IndexError):
                continue

            # Build 4x4 camera-to-world matrix from quaternion
            # scipy.spatial.transform.Rotation expects [x, y, z, w] format
            rot = R.from_quat([qx, qy, qz, qw])
            rot_mat = rot.as_matrix()

            pose = np.eye(4)
            pose[:3, :3] = rot_mat
            pose[:3, 3] = np.array([tx, ty, tz])
            poses.append(pose)

    if not poses:
        raise ValueError(f"No valid poses found in {images_txt_path}")
    return np.stack(poses, axis=0)


def load_camera_intrinsics(
    K_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Load or compute camera intrinsics matrix K.

    Args:
        K_path: Path to .npy/.npz file containing K matrix/matrices.
        data_dir: Path to COLMAP data directory (for auto-detection).
        image_width: Image width (used if no K is provided).
        image_height: Image height (used if no K is provided).

    Returns:
        Camera intrinsics as numpy array [3, 3] or [N, 3, 3] if per-image Ks.
        Returns None if no intrinsics can be determined.
    """
    if K_path and os.path.exists(K_path):
        K_data = np.load(K_path)
        if isinstance(K_data, np.lib.npyio.NpzFile):
            K = K_data[K_data.files[0]]
        else:
            K = K_data
        print(f"Loaded camera intrinsics from {K_path}: shape {K.shape}")
        return K

    if data_dir:
        # Try to load from COLMAP sparse reconstruction
        K = load_colmap_intrinsics(data_dir)
        if K is not None:
            return K

    if image_width and image_height:
        # Default: assume fx = fy = image_width, cx = image_width/2, cy = image_height/2
        fx = fy = float(image_width)
        cx = image_width / 2.0
        cy = image_height / 2.0
        K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1],
        ], dtype=np.float32)
        print(f"Using default intrinsics: {K.tolist()}")
        return K

    return None


def load_colmap_intrinsics(data_dir: str) -> Optional[np.ndarray]:
    """Load camera intrinsics from COLMAP sparse reconstruction.

    Args:
        data_dir: Path to COLMAP data directory.

    Returns:
        K matrix as numpy array [3, 3] (assumes single camera) or [N, 3, 3] (per-image).
        Returns None if COLMAP files not found.
    """
    colmap_dir = os.path.join(data_dir, "sparse/0")
    if not os.path.exists(colmap_dir):
        colmap_dir = os.path.join(data_dir, "sparse")
    cameras_txt = os.path.join(colmap_dir, "cameras.txt")
    if not os.path.exists(cameras_txt):
        return None

    Ks = []
    camera_ids = []
    with open(cameras_txt, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            try:
                camera_id = int(parts[0])
                model = parts[1]
                width = int(parts[2])
                height = int(parts[3])
                fx = float(parts[4])
                fy = float(parts[5])
                cx = float(parts[6])
                cy = float(parts[7])
            except (ValueError, IndexError):
                continue

            K = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1],
            ], dtype=np.float32)
            Ks.append((camera_id, K, width, height))
            camera_ids.append(camera_id)

    if not Ks:
        return None

    print(f"Loaded {len(Ks)} cameras from COLMAP")
    if len(Ks) == 1:
        return Ks[0][1]
    return Ks


def load_test_camera_data(
    data_dir: str,
    test_every: int = 8,
    factor: int = 1,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[int, int]]]:
    """Load test camera data from a COLMAP-style directory.

    This function mimics the data loading from gsplat examples/datasets/colmap.py.

    Args:
        data_dir: Path to COLMAP data directory.
        test_every: Every N images is a test image. Default: 8.
        factor: Downsampling factor for images. Default: 1.

    Returns:
        Tuple of (camtoworlds, images, image_sizes):
            - camtoworlds: List of [4, 4] camera-to-world matrices.
            - images: List of [H, W, 3] uint8 images.
            - image_sizes: List of (width, height) tuples.
    """
    try:
        from datasets.colmap import Parser, Dataset
    except ImportError as e:
        print(f"Could not import COLMAP dataset parser: {e}")
        print("Falling back to manual loading...")
        # Fallback: load images from test_images subdirectory
        test_dir = os.path.join(data_dir, "test_images")
        if not os.path.exists(test_dir):
            test_dir = os.path.join(data_dir, "images")
        images, image_sizes = load_test_images(test_dir)
        # Generate default poses if not available
        num_images = len(images)
        camtoworlds = [np.eye(4, dtype=np.float32) for _ in range(num_images)]
        return camtoworlds, images, image_sizes

    parser = Parser(data_dir=data_dir, factor=factor, normalize=True, test_every=test_every)
    dataset = Dataset(parser, split="val")

    camtoworlds = []
    images = []
    image_sizes = []

    for i in range(len(dataset)):
        data = dataset[i]
        camtoworlds.append(data["camtoworld"].numpy())
        img = (data["image"].numpy()).astype(np.uint8)
        images.append(img)
        image_sizes.append((img.shape[1], img.shape[0]))

    return camtoworlds, images, image_sizes


def build_camera_params(
    camtoworlds: List[np.ndarray],
    Ks: Union[np.ndarray, List[np.ndarray]],
    image_width: int,
    image_height: int,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build camera parameters for rasterization.

    Args:
        camtoworlds: List of [4, 4] camera-to-world matrices.
        Ks: Camera intrinsics [3, 3] or [N, 3, 3].
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        device: Device for tensors.

    Returns:
        Tuple of (viewmats, camera_Ks):
            - viewmats: World-to-camera matrices [N, 4, 4].
            - camera_Ks: Camera intrinsics [N, 3, 3].
    """
    N = len(camtoworlds)

    # Convert camtoworlds to viewmats (world-to-camera)
    camtoworlds_arr = np.stack(camtoworlds, axis=0)  # [N, 4, 4]
    viewmats = np.linalg.inv(camtoworlds_arr)  # [N, 4, 4] world-to-camera

    # Handle intrinsics
    if isinstance(Ks, np.ndarray):
        if Ks.ndim == 2:
            # Single K for all cameras: broadcast to [N, 3, 3]
            Ks = np.broadcast_to(Ks[np.newaxis], (N, 3, 3))
        elif Ks.ndim == 3:
            # Already [N, 3, 3]
            pass
        else:
            raise ValueError(f"Unexpected K shape: {Ks.shape}")
    else:
        Ks = np.stack(Ks, axis=0)

    viewmats = torch.from_numpy(viewmats).float().to(device)
    camera_Ks = torch.from_numpy(Ks).float().to(device)

    return viewmats, camera_Ks


def render_scene(
    splats: Dict[str, torch.Tensor],
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = 3,
    device: str = "cuda",
    background_color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    packed: bool = True,
    rasterize_mode: RasterizeMode = "classic",
) -> torch.Tensor:
    """Render a scene using gsplat rasterization.

    Args:
        splats: Dictionary of Gaussian parameters with keys:
            means, scales, quats, opacities, sh0, shN (or colors).
        viewmats: World-to-camera matrices [N_cams, 4, 4].
        Ks: Camera intrinsics [N_cams, 3, 3].
        width: Image width in pixels.
        height: Image height in pixels.
        sh_degree: Spherical harmonics degree for view-dependent coloring.
        device: Device for computation.
        background_color: RGB background color. Default: black.
        packed: Use packed mode for rasterization. Default: True.
        rasterize_mode: Rasterization mode ('classic' or 'antialiased').

    Returns:
        Rendered images [N_cams, H, W, 3], values in [0, 1] range.
    """
    if rasterization is None:
        raise RuntimeError("gsplat.rasterization is not available")

    if viewmats.ndim == 2:
        viewmats = viewmats.unsqueeze(0)
    if Ks.ndim == 2:
        Ks = Ks.unsqueeze(0)
    if viewmats.ndim != 3 or viewmats.shape[-2:] != (4, 4):
        raise ValueError(f"viewmats must have shape [C, 4, 4], got {tuple(viewmats.shape)}")
    if Ks.ndim != 3 or Ks.shape[-2:] != (3, 3):
        raise ValueError(f"Ks must have shape [C, 3, 3], got {tuple(Ks.shape)}")
    if viewmats.shape[0] != Ks.shape[0]:
        raise ValueError(
            f"viewmats and Ks must have the same number of cameras, got "
            f"{viewmats.shape[0]} and {Ks.shape[0]}"
        )

    means = splats["means"].to(device)
    quats = splats["quats"].to(device)  # unnormalized, rasterization normalizes internally
    scales = torch.exp(splats["scales"].to(device))  # convert log-scales to scales
    opacities = torch.sigmoid(splats["opacities"].to(device))  # convert logit to sigmoid

    # Build SH colors
    # sh0: [N, 1, 3], shN: [N, K-1, 3] where K = (sh_degree + 1)^2
    if "sh0" in splats and "shN" in splats:
        colors = torch.cat([splats["sh0"].to(device), splats["shN"].to(device)], dim=1)
    elif "colors" in splats:
        colors = torch.sigmoid(splats["colors"].to(device))  # [N, 3]
    else:
        raise ValueError(
            "Splats must contain either ('sh0', 'shN') or 'colors'. "
            f"Available keys: {list(splats.keys())}"
        )

    # Build background tensor
    background = torch.tensor(background_color, device=device, dtype=torch.float32)
    C = viewmats.shape[0]  # number of cameras
    background_batch = background.unsqueeze(0).expand(C, -1)  # [C, 3]

    # Determine SH degree to activate
    K_total = colors.shape[1]  # total SH bands
    K_needed = (sh_degree + 1) ** 2
    if K_needed > K_total:
        print(f"Warning: sh_degree={sh_degree} requires {K_needed} bands, "
              f"but only {K_total} available. Clamping.")
        sh_degree_active = int(np.sqrt(K_total) - 1)
    else:
        sh_degree_active = sh_degree

    with torch.no_grad():
        render_colors, render_alphas, _ = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            backgrounds=background_batch,
            sh_degree=sh_degree_active,
            packed=packed,
            rasterize_mode=rasterize_mode,
            render_mode="RGB",
        )

    # render_colors shape:
    #   packed=True:  [nnz, D]
    #   packed=False: [C, H, W, 3]
    if packed:
        # For packed mode, we'd need to handle sparse output differently
        # This should not happen with the current code since we use packed=False
        render_colors = render_colors.squeeze(0)  # [H, W, 3]
    else:
        if render_colors.ndim != 4:
            raise ValueError(
                f"Expected non-packed render output with shape [C, H, W, 3], "
                f"got {tuple(render_colors.shape)}"
            )
        render_colors = render_colors.squeeze(0)  # [H, W, 3] for C=1

    # Clamp to valid range
    render_colors = torch.clamp(render_colors, 0.0, 1.0)

    return render_colors


def evaluate_nvs(
    splats: Dict[str, torch.Tensor],
    test_images: List[np.ndarray],
    camtoworlds: Optional[List[np.ndarray]] = None,
    Ks: Optional[Union[np.ndarray, List[np.ndarray]]] = None,
    sh_degree: int = DEFAULT_SH_DEGREE,
    device: str = "cuda",
    lpips_net: str = "alex",
    output_dir: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate Novel View Synthesis quality.

    Renders test views and computes PSNR, SSIM, LPIPS against ground truth.

    Args:
        splats: Gaussian parameters dictionary.
        test_images: List of ground truth images [H, W, 3], uint8.
        camtoworlds: Optional camera poses for test views. If provided, uses
            these poses. Otherwise uses identity poses.
        Ks: Camera intrinsics. Required if camtoworlds is provided.
        sh_degree: Spherical harmonics degree. Default: 3.
        device: Device for rendering.
        lpips_net: LPIPS network type ('alex' or 'vgg'). Default: 'alex'.
        output_dir: Optional directory to save rendered images.

    Returns:
        Dictionary with per-image and averaged metrics.
    """
    if camtoworlds is None:
        # No poses provided: use identity poses
        camtoworlds = [np.eye(4, dtype=np.float32) for _ in test_images]
    if Ks is None:
        # Use default intrinsics based on first image
        h, w = test_images[0].shape[:2]
        fx = fy = float(max(w, h))
        Ks = np.array([
            [fx, 0, w / 2],
            [0, fy, h / 2],
            [0, 0, 1],
        ], dtype=np.float32)

    # Build LPIPS metric
    lpips_metric = LPIPSMetric(net=lpips_net, device=device)

    psnr_values = []
    ssim_values = []
    lpips_values = []

    num_test = len(test_images)
    print(f"\nEvaluating NVS quality on {num_test} test views...")

    for i in range(num_test):
        img_gt = test_images[i]  # [H, W, 3], uint8
        h, w = img_gt.shape[:2]

        # Get camera parameters for this view
        viewmat = np.linalg.inv(camtoworlds[i])  # w2c
        K = Ks if Ks.ndim == 2 else Ks[i]
        viewmat_tensor = torch.from_numpy(viewmat).float().unsqueeze(0).to(device)
        K_tensor = torch.from_numpy(K).float().unsqueeze(0).to(device)

        # Render
        rendered = render_scene(
            splats=splats,
            viewmats=viewmat_tensor.squeeze(0),
            Ks=K_tensor.squeeze(0),
            width=w,
            height=h,
            sh_degree=sh_degree,
            device=device,
        )  # [H, W, 3]

        # Convert GT to [0, 1] float
        gt_tensor = torch.from_numpy(img_gt).float().to(device) / 255.0

        # Save rendered image if output dir is provided
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f"render_{i:04d}.png")
            render_np = (rendered.cpu().numpy() * 255).astype(np.uint8)
            imageio.imwrite(out_path, render_np)

        # Compute metrics
        # Shape: [H, W, 3] for both
        pred = rendered.unsqueeze(0)  # [1, H, W, 3]
        gt = gt_tensor.unsqueeze(0)   # [1, H, W, 3]

        psnr = psnr_metric(pred, gt, max_val=1.0)
        ssim = ssim_metric(pred, gt, data_range=1.0)
        lpips = lpips_metric.compute(pred, gt)

        psnr_values.append(psnr.item() if isinstance(psnr, torch.Tensor) else psnr)
        ssim_values.append(ssim.item() if isinstance(ssim, torch.Tensor) else ssim)
        lpips_values.append(lpips.item() if isinstance(lpips, torch.Tensor) else lpips)

        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1}/{num_test}] PSNR: {psnr_values[-1]:.2f}, "
                  f"SSIM: {ssim_values[-1]:.4f}, LPIPS: {lpips_values[-1]:.4f}")

    results = {
        "psnr_avg": float(np.mean(psnr_values)),
        "psnr_std": float(np.std(psnr_values)),
        "psnr_min": float(np.min(psnr_values)),
        "psnr_max": float(np.max(psnr_values)),
        "ssim_avg": float(np.mean(ssim_values)),
        "ssim_std": float(np.std(ssim_values)),
        "ssim_min": float(np.min(ssim_values)),
        "ssim_max": float(np.max(ssim_values)),
        "lpips_avg": float(np.mean(lpips_values)),
        "lpips_std": float(np.std(lpips_values)),
        "lpips_min": float(np.min(lpips_values)),
        "lpips_max": float(np.max(lpips_values)),
        "num_images": num_test,
        "per_image_psnr": [float(v) for v in psnr_values],
        "per_image_ssim": [float(v) for v in ssim_values],
        "per_image_lpips": [float(v) for v in lpips_values],
    }

    return results


def evaluate_poses(
    poses_pred: Union[torch.Tensor, np.ndarray, List[np.ndarray]],
    poses_gt: Union[torch.Tensor, np.ndarray, List[np.ndarray]],
    scale_aligned: bool = True,
) -> Dict[str, float]:
    """Evaluate camera pose accuracy.

    Args:
        poses_pred: Predicted camera poses [N, 4, 4].
        poses_gt: Ground truth camera poses [N, 4, 4].
        scale_aligned: Whether to use similarity alignment (with scale).
            Default: True.

    Returns:
        Dictionary with pose accuracy metrics.
    """
    # Convert to numpy
    if isinstance(poses_pred, torch.Tensor):
        poses_pred = poses_pred.detach().cpu().numpy()
    if isinstance(poses_gt, torch.Tensor):
        poses_gt = poses_gt.detach().cpu().numpy()

    if isinstance(poses_pred, list):
        poses_pred = np.stack(poses_pred, axis=0)
    if isinstance(poses_gt, list):
        poses_gt = np.stack(poses_gt, axis=0)

    metrics = compute_pose_metrics(poses_pred, poses_gt, scale_aligned=scale_aligned)

    print(f"\nPose Accuracy Results:")
    print(f"  ATE RMSE: {metrics['ate_rmse']:.4f} m")
    print(f"  ATE Mean: {metrics['ate_mean']:.4f} m")
    print(f"  Rotation Error Avg: {metrics['rotation_error_avg']:.2f} deg")
    print(f"  Rotation Error Median: {metrics['rotation_error_median']:.2f} deg")

    return metrics


def get_optimized_poses_from_checkpoint(
    checkpoint: Dict[str, Any],
    num_cameras: int,
) -> Optional[torch.Tensor]:
    """Extract optimized camera poses from checkpoint.

    If the checkpoint contains pose optimization data (pose_adjust), this
    reconstructs the optimized camera poses.

    Args:
        checkpoint: Full checkpoint dictionary.
        num_cameras: Number of cameras in the scene.

    Returns:
        Optimized camera poses [num_cameras, 4, 4] or None if not available.
    """
    if "pose_adjust" not in checkpoint:
        return None

    pose_adjust = checkpoint["pose_adjust"]
    if pose_adjust is None:
        return None

    # pose_adjust is a state dict from a CameraOptModule
    # It typically contains delta translations and rotations per camera
    # The exact format depends on the camera optimization implementation

    # Try to extract delta transforms
    # Common format: contains 'delta_translation' and 'delta_rotation'
    if "delta_translation" in pose_adjust:
        delta_t = pose_adjust["delta_translation"]  # [N, 3]
        if "delta_rotation" in pose_adjust:
            delta_R = pose_adjust["delta_rotation"]  # [N, 4] quaternion or [N, 3, 3]
        else:
            delta_R = None

        # Build delta 4x4 transforms
        N = delta_t.shape[0]
        delta_poses = []
        for i in range(N):
            pose = np.eye(4, dtype=np.float32)
            if delta_R is not None:
                if delta_R.ndim == 2 and delta_R.shape[1] == 4:
                    # Quaternion
                    rot = R.from_quat(delta_R[i].numpy())
                    pose[:3, :3] = rot.as_matrix()
                elif delta_R.ndim == 2 and delta_R.shape[1] == 3:
                    # Rodrigues or rotation matrix
                    pose[:3, :3] = delta_R[i].numpy()
                else:
                    pose[:3, :3] = np.eye(3)
            pose[:3, 3] = delta_t[i].numpy() if isinstance(delta_t, torch.Tensor) else delta_t[i]
            delta_poses.append(pose)
        return torch.from_numpy(np.stack(delta_poses)).float()

    # Generic fallback: check if it's a direct pose tensor
    for key in ["poses", "camtoworlds", "c2w", "w2c"]:
        if key in pose_adjust:
            data = pose_adjust[key]
            if isinstance(data, torch.Tensor):
                if data.shape == (num_cameras, 4, 4):
                    return data
            elif isinstance(data, np.ndarray):
                if data.shape == (num_cameras, 4, 4):
                    return torch.from_numpy(data).float()

    print(f"Warning: Could not extract optimized poses from checkpoint.")
    print(f"  pose_adjust keys: {list(pose_adjust.keys())}")
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate 3D Gaussian Splatting scene quality.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Checkpoint
    parser.add_argument(
        "--checkpoint", "-c", type=str, required=True,
        help="Path to the checkpoint .pt file.",
    )

    # Data sources (mutually exclusive combinations handled below)
    parser.add_argument(
        "--test_images", "-i", type=str, default=None,
        help="Path to directory containing test images (PNG/JPG).",
    )
    parser.add_argument(
        "--data_dir", "-d", type=str, default=None,
        help="Path to COLMAP-style data directory with sparse/ and images/.",
    )
    parser.add_argument(
        "--image_list", type=str, default=None,
        help="Path to text file with list of image filenames to evaluate (one per line). "
             "Used with --test_images.",
    )

    # Camera parameters
    parser.add_argument(
        "--gt_poses", type=str, default=None,
        help="Path to ground truth camera poses (.npy or images.txt COLMAP format).",
    )
    parser.add_argument(
        "--pred_poses", type=str, default=None,
        help="Path to predicted/optimized camera poses (if not in checkpoint).",
    )
    parser.add_argument(
        "--K", type=str, default=None,
        help="Path to camera intrinsics (.npy). If not provided, uses defaults.",
    )
    parser.add_argument(
        "--test_every", type=int, default=8,
        help="Every N images is a test image (for COLMAP data loading).",
    )
    parser.add_argument(
        "--factor", type=int, default=1,
        help="Image downsampling factor (for COLMAP data loading).",
    )

    # Evaluation options
    parser.add_argument(
        "--sh_degree", type=int, default=DEFAULT_SH_DEGREE,
        help="Spherical harmonics degree for rendering.",
    )
    parser.add_argument(
        "--packed", action="store_true",
        help="Use packed mode for rasterization (more memory efficient).",
    )
    parser.add_argument(
        "--antialiased", action="store_true",
        help="Use antialiased rasterization mode.",
    )
    parser.add_argument(
        "--lpips_net", type=str, default="alex", choices=["alex", "vgg"],
        help="LPIPS network type.",
    )
    parser.add_argument(
        "--scale_aligned", action="store_true", default=True,
        help="Use similarity transform (with scale) for ATE alignment.",
    )
    parser.add_argument(
        "--no_scale_aligned", action="store_false", dest="scale_aligned",
        help="Use rigid transform (no scale) for ATE alignment.",
    )

    # Output
    parser.add_argument(
        "--output", "-o", type=str, default="scores.json",
        help="Path to output JSON file for metrics.",
    )
    parser.add_argument(
        "--render_output", type=str, default=None,
        help="Path to directory to save rendered test images.",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to use for evaluation.",
    )

    args = parser.parse_args()

    # Determine device
    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA not available, using CPU.")
        device = "cpu"

    # ============================================================
    # Load checkpoint
    # ============================================================
    splats, checkpoint_meta = load_checkpoint(args.checkpoint, device=device)

    # ============================================================
    # Load test data
    # ============================================================
    test_images = None
    camtoworlds = None
    Ks = None

    if args.data_dir:
        # Load from COLMAP directory
        print(f"\nLoading test data from COLMAP directory: {args.data_dir}")
        camtoworlds, test_images, image_sizes = load_test_camera_data(
            args.data_dir, test_every=args.test_every, factor=args.factor
        )
        # Use first image to set intrinsics if K not provided
        if args.K:
            Ks = load_camera_intrinsics(args.K)
        else:
            # Load from COLMAP sparse
            try:
                from datasets.colmap import Parser
                p = Parser(data_dir=args.data_dir, factor=args.factor,
                          normalize=True, test_every=args.test_every)
                Ks = list(p.Ks_dict.values())[0]  # Single camera assumed
                if len(image_sizes) > 0:
                    w, h = image_sizes[0]
                    # Adjust K for actual image size
                    Ks = Ks.copy()
                    Ks[:2, :] *= (w / (p.imsize_dict[list(p.Ks_dict.keys())[0]][0]),
                                   h / (p.imsize_dict[list(p.Ks_dict.keys())[0]][1]))
                Ks = Ks.astype(np.float32)
            except Exception as e:
                print(f"Warning: Could not load COLMAP intrinsics: {e}")

    elif args.test_images:
        # Load from test images directory
        print(f"\nLoading test images from: {args.test_images}")
        image_list = None
        if args.image_list:
            with open(args.image_list, "r") as f:
                image_list = [line.strip() for line in f if line.strip()]
        test_images, image_sizes = load_test_images(args.test_images, image_list)

        if args.K:
            Ks = load_camera_intrinsics(args.K)

    else:
        print("\nWarning: No test data source provided. Use --test_images or --data_dir.")

    # ============================================================
    # Load poses
    # ============================================================
    poses_pred = None
    poses_gt = None

    if args.gt_poses:
        print(f"\nLoading ground truth poses from: {args.gt_poses}")
        poses_gt = load_gt_poses(args.gt_poses)

    if args.pred_poses:
        print(f"\nLoading predicted poses from: {args.pred_poses}")
        poses_pred = load_gt_poses(args.pred_poses)
    elif "pose_adjust" in checkpoint_meta:
        # Extract optimized poses from checkpoint
        num_cams = len(camtoworlds) if camtoworlds else 0
        if num_cams > 0:
            poses_pred = get_optimized_poses_from_checkpoint(checkpoint_meta, num_cams)
            if poses_pred is not None:
                print(f"  Loaded optimized poses from checkpoint: {poses_pred.shape}")

    # ============================================================
    # Run evaluations
    # ============================================================
    results = {
        "checkpoint": args.checkpoint,
        "step": checkpoint_meta.get("step", "unknown"),
        "num_gaussians": len(splats["means"]),
        "sh_degree": args.sh_degree,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    # NVS evaluation
    if test_images:
        tic = time.time()
        nvs_results = evaluate_nvs(
            splats=splats,
            test_images=test_images,
            camtoworlds=camtoworlds,
            Ks=Ks,
            sh_degree=args.sh_degree,
            device=device,
            lpips_net=args.lpips_net,
            output_dir=args.render_output,
        )
        elapsed = time.time() - tic

        results["nvs"] = nvs_results
        results["nvs"]["eval_time_seconds"] = elapsed

        print(f"\nNVS Results (PSNR / SSIM / LPIPS):")
        print(f"  PSNR: {nvs_results['psnr_avg']:.2f} +/- {nvs_results['psnr_std']:.2f} dB "
              f"[{nvs_results['psnr_min']:.2f}, {nvs_results['psnr_max']:.2f}]")
        print(f"  SSIM: {nvs_results['ssim_avg']:.4f} +/- {nvs_results['ssim_std']:.4f} "
              f"[{nvs_results['ssim_min']:.4f}, {nvs_results['ssim_max']:.4f}]")
        print(f"  LPIPS: {nvs_results['lpips_avg']:.4f} +/- {nvs_results['lpips_std']:.4f} "
              f"[{nvs_results['lpips_min']:.4f}, {nvs_results['lpips_max']:.4f}]")
        print(f"  Eval time: {elapsed:.2f}s ({elapsed/len(test_images)*1000:.1f}ms/image)")

    # Pose evaluation
    if poses_gt is not None:
        if poses_pred is None:
            # Use checkpoint's optimized poses if available
            if "pose_adjust" in checkpoint_meta:
                num_cams = len(poses_gt) if poses_gt.ndim == 3 else 0
                poses_pred = get_optimized_poses_from_checkpoint(checkpoint_meta, num_cams)
            if poses_pred is None:
                print("\nWarning: Ground truth poses provided but no predicted poses. "
                      "Provide --pred_poses or ensure checkpoint has pose_adjust data.")

        if poses_pred is not None:
            pose_results = evaluate_poses(
                poses_pred=poses_pred,
                poses_gt=poses_gt,
                scale_aligned=args.scale_aligned,
            )
            results["pose"] = pose_results

    # ============================================================
    # Save results
    # ============================================================
    output_path = args.output
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Print summary line
    summary = f"step={results['step']}"
    if "nvs" in results:
        summary += f" PSNR={results['nvs']['psnr_avg']:.2f} SSIM={results['nvs']['ssim_avg']:.4f} LPIPS={results['nvs']['lpips_avg']:.4f}"
    if "pose" in results:
        summary += f" ATE={results['pose']['ate_rmse']:.4f}m rot_err={results['pose']['rotation_error_avg']:.2f}deg"
    print(f"\nSUMMARY: {summary}")

    return results


if __name__ == "__main__":
    main()
