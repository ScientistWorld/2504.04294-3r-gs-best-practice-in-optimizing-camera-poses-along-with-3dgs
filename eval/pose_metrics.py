# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Camera pose accuracy metrics for 3D Gaussian Splatting evaluation.

Provides:
- ATE (Absolute Trajectory Error) RMSE in meters
- Average rotation error in degrees
- Procrustes / similarity alignment for pose comparison

These metrics are used when ground truth camera poses are available, e.g., from
COLMAP SfM reconstruction or known camera trajectories.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

# Optional dependency checks
try:
    from scipy.linalg import orthogonal_procrustes
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False


def compute_camera_ate(
    poses_pred: Union[torch.Tensor, np.ndarray],
    poses_gt: Union[torch.Tensor, np.ndarray],
    scale_aligned: bool = True,
    pose_convention: str = "auto",
) -> Tuple[float, np.ndarray]:
    """Compute Absolute Trajectory Error (ATE) RMSE in meters.

    ATE measures the difference between predicted and ground truth camera positions.
    This is the standard metric used in visual localization and SLAM evaluation.

    The poses are first aligned using a similarity transformation (translation,
    rotation, and optionally scale) via Procrustes analysis, then the Euclidean
    distance between positions is computed.

    Args:
        poses_pred: Predicted camera poses, shape [N, 4, 4].
            Can be camera-to-world or world-to-camera matrices.
        poses_gt: Ground truth camera poses, shape [N, 4, 4].
            Same convention as poses_pred. Must have same convention as poses_pred.
        scale_aligned: If True, compute similarity transform (with scale) for alignment.
            If False, compute Euclidean/Rigid alignment (rotation + translation only).
            Default: True. Set to False for scenes where scale is known.
        pose_convention: Pose convention for both inputs. Supported values:
            ``"c2w"`` for camera-to-world, ``"w2c"`` for world-to-camera,
            and ``"auto"``. ``"auto"`` defaults to camera-to-world because the
            prepared benchmark scenes store camera centers directly in the
            translation column.

    Returns:
        Tuple of (ate_rmse, per_frame_errors):
            - ate_rmse: Root mean squared error in meters.
            - per_frame_errors: Per-frame ATE errors in meters, shape [N].

    Example:
        >>> ate_rmse, errors = compute_camera_ate(pred_poses, gt_poses)
        >>> print(f"ATE RMSE: {ate_rmse:.4f} m")
    """
    # Convert to numpy if needed
    if isinstance(poses_pred, torch.Tensor):
        poses_pred = poses_pred.detach().cpu().numpy()
    if isinstance(poses_gt, torch.Tensor):
        poses_gt = poses_gt.detach().cpu().numpy()

    assert poses_pred.shape == poses_gt.shape, (
        f"Shape mismatch: pred {poses_pred.shape} vs gt {poses_gt.shape}"
    )
    assert poses_pred.shape[-2:] == (4, 4), f"Expected [N, 4, 4], got {poses_pred.shape}"

    N = poses_pred.shape[0]

    # Extract positions from 4x4 matrices
    # Handle both camera-to-world and world-to-camera conventions
    pos_pred = extract_positions(poses_pred, pose_convention=pose_convention)
    pos_gt = extract_positions(poses_gt, pose_convention=pose_convention)

    # Align predicted positions to ground truth
    pos_pred_aligned = align_positions_procrustes(pos_pred, pos_gt, scale=scale_aligned)

    # Compute per-frame errors
    errors = np.linalg.norm(pos_pred_aligned - pos_gt, axis=1)
    ate_rmse = np.sqrt(np.mean(errors**2))

    return float(ate_rmse), errors


def compute_rotation_error(
    poses_pred: Union[torch.Tensor, np.ndarray],
    poses_gt: Union[torch.Tensor, np.ndarray],
) -> Tuple[float, np.ndarray]:
    """Compute average rotation error in degrees between predicted and ground truth poses.

    The rotation error is computed as the geodesic distance between rotation matrices
    (or quaternions) converted to degrees. This is computed using the angle of the
    relative rotation between predicted and ground truth.

    Args:
        poses_pred: Predicted camera poses, shape [N, 4, 4].
            Can be camera-to-world or world-to-camera matrices.
        poses_gt: Ground truth camera poses, shape [N, 4, 4].
            Same convention as poses_pred.

    Returns:
        Tuple of (avg_rotation_error, per_frame_errors):
            - avg_rotation_error: Mean rotation error in degrees.
            - per_frame_errors: Per-frame rotation errors in degrees, shape [N].

    Example:
        >>> avg_err, errors = compute_rotation_error(pred_poses, gt_poses)
        >>> print(f"Avg rotation error: {avg_err:.2f} degrees")
    """
    # Convert to numpy if needed
    if isinstance(poses_pred, torch.Tensor):
        poses_pred = poses_pred.detach().cpu().numpy()
    if isinstance(poses_gt, torch.Tensor):
        poses_gt = poses_gt.detach().cpu().numpy()

    assert poses_pred.shape == poses_gt.shape, (
        f"Shape mismatch: pred {poses_pred.shape} vs gt {poses_gt.shape}"
    )
    assert poses_pred.shape[-2:] == (4, 4), f"Expected [N, 4, 4], got {poses_pred.shape}"

    N = poses_pred.shape[0]
    per_frame_errors = np.zeros(N)

    for i in range(N):
        # Extract 3x3 rotation matrices from 4x4 poses
        # Handle both camera-to-world and world-to-camera
        rot_pred = extract_rotation(poses_pred[i])
        rot_gt = extract_rotation(poses_gt[i])

        # Compute relative rotation: R_rel = R_gt^T @ R_pred
        # This gives the rotation error
        try:
            rot_rel = rot_gt.T @ rot_pred
        except np.linalg.LinAlgError:
            # Fallback for singular matrices
            rot_rel = np.linalg.inv(rot_gt) @ rot_pred

        # Convert relative rotation to angle (geodesic distance)
        # For a rotation matrix, trace(R_rel) = 1 + 2*cos(theta)
        trace = np.clip(np.trace(rot_rel), -3.0, 3.0)
        angle_rad = np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0))
        angle_deg = np.degrees(angle_rad)

        per_frame_errors[i] = angle_deg

    avg_error = float(np.mean(per_frame_errors))
    return avg_error, per_frame_errors


def extract_positions(poses: np.ndarray, pose_convention: str = "auto") -> np.ndarray:
    """Extract camera positions from 4x4 pose matrices.

    Handles both camera-to-world (position = translation column) and
    world-to-camera (position = -R^T @ t) conventions.

    Args:
        poses: Pose matrices, shape [N, 4, 4].
        pose_convention: One of ``"c2w"``, ``"w2c"``, or ``"auto"``.

    Returns:
        Camera positions, shape [N, 3].
    """
    if poses.shape[-2:] != (4, 4):
        raise ValueError(f"Expected [N, 4, 4] or [4, 4], got {poses.shape}")

    single = poses.ndim == 2
    if single:
        poses = poses[np.newaxis, ...]

    if pose_convention not in {"auto", "c2w", "w2c"}:
        raise ValueError(f"Unknown pose convention: {pose_convention}")

    convention = "c2w" if pose_convention == "auto" else pose_convention
    positions = np.zeros((poses.shape[0], 3))
    for i in range(poses.shape[0]):
        R_mat = poses[i, :3, :3]
        t = poses[i, :3, 3]
        if convention == "c2w":
            positions[i] = t
        else:
            positions[i] = -R_mat.T @ t

    if single:
        positions = positions[0]
    return positions


def extract_rotation(pose: np.ndarray) -> np.ndarray:
    """Extract 3x3 rotation matrix from a 4x4 pose matrix.

    Args:
        pose: 4x4 pose matrix, shape [4, 4].

    Returns:
        3x3 rotation matrix, shape [3, 3].
    """
    return pose[:3, :3]


def align_positions_procrustes(
    positions_pred: np.ndarray,
    positions_gt: np.ndarray,
    scale: bool = True,
) -> np.ndarray:
    """Align predicted positions to ground truth using Procrustes analysis.

    This finds the optimal similarity transformation (rotation R, translation t,
    and optionally scale s) that minimizes ||s * R @ pred_pos + t - gt_pos||.

    This is the standard approach for ATE computation in SLAM/visual odometry.

    Args:
        positions_pred: Predicted positions, shape [N, 3].
        positions_gt: Ground truth positions, shape [N, 3].
        scale: If True, compute similarity transform (with scale).
            If False, compute Euclidean/Rigid alignment (rotation + translation only).

    Returns:
        Aligned predicted positions, shape [N, 3].
    """
    if isinstance(positions_pred, torch.Tensor):
        positions_pred = positions_pred.detach().cpu().numpy()
    if isinstance(positions_gt, torch.Tensor):
        positions_gt = positions_gt.detach().cpu().numpy()

    assert positions_pred.shape == positions_gt.shape
    assert positions_pred.ndim == 2 and positions_pred.shape[1] == 3

    # Center the point clouds
    centroid_pred = np.mean(positions_pred, axis=0)
    centroid_gt = np.mean(positions_gt, axis=0)

    pred_centered = positions_pred - centroid_pred
    gt_centered = positions_gt - centroid_gt

    # Compute optimal rotation using SVD (Kabsch algorithm)
    H = pred_centered.T @ gt_centered
    U, S, Vt = np.linalg.svd(H)
    R_opt = Vt.T @ U.T

    # Handle reflection case (ensure proper rotation with det(R) = 1)
    if np.linalg.det(R_opt) < 0:
        Vt[-1, :] *= -1
        R_opt = Vt.T @ U.T

    # Compute optimal scale
    if scale:
        # s = trace(S) / sum of squared norms
        s_opt = np.sum(S) / (np.sum(pred_centered**2) + 1e-10)
    else:
        s_opt = 1.0

    # Apply transformation
    positions_aligned = s_opt * (R_opt @ pred_centered.T).T + centroid_gt

    return positions_aligned


def align_poses_procrustes(
    poses_pred: Union[torch.Tensor, np.ndarray],
    poses_gt: Union[torch.Tensor, np.ndarray],
    method: str = "similarity",
    pose_convention: str = "auto",
) -> np.ndarray:
    """Align predicted poses to ground truth using Procrustes analysis.

    This aligns the full 6-DoF poses (position and rotation) by finding the
    optimal similarity or Euclidean transformation that maps predicted to ground truth.

    Args:
        poses_pred: Predicted camera poses, shape [N, 4, 4].
        poses_gt: Ground truth camera poses, shape [N, 4, 4].
        method: Alignment method. Options:
            - 'similarity': similarity transform (rotation + translation + scale)
            - 'rigid': Euclidean/rigid transform (rotation + translation only)
            Default: 'similarity'.

    Returns:
        Aligned predicted poses, shape [N, 4, 4], as numpy array.

    Example:
        >>> aligned = align_poses_procrustes(pred_poses, gt_poses, method='similarity')
    """
    if method not in ("similarity", "rigid"):
        raise ValueError(f"Unknown method: {method}. Use 'similarity' or 'rigid'.")

    # Convert to numpy
    if isinstance(poses_pred, torch.Tensor):
        poses_pred = poses_pred.detach().cpu().numpy()
    if isinstance(poses_gt, torch.Tensor):
        poses_gt = poses_gt.detach().cpu().numpy()

    assert poses_pred.shape == poses_gt.shape
    assert poses_pred.shape == (poses_pred.shape[0], 4, 4)

    # Extract positions
    pos_pred = extract_positions(poses_pred, pose_convention=pose_convention)
    pos_gt = extract_positions(poses_gt, pose_convention=pose_convention)

    # Align positions
    pos_aligned = align_positions_procrustes(pos_pred, pos_gt, scale=(method == "similarity"))

    # For rotation: compute optimal rotation between the residual position differences
    # using Umeyama algorithm or similar
    # For simplicity, we apply the rotation computed during position alignment
    # and then extract the rotation from the aligned poses

    # Build aligned 4x4 poses
    # We need to also apply the rotation to the orientation part
    centroid_pred = np.mean(pos_pred, axis=0)
    centroid_gt = np.mean(pos_gt, axis=0)

    pred_centered = pos_pred - centroid_pred
    H = pred_centered.T @ (pos_gt - centroid_gt)
    U, S, Vt = np.linalg.svd(H)
    R_opt = Vt.T @ U.T
    if np.linalg.det(R_opt) < 0:
        Vt[-1, :] *= -1
        R_opt = Vt.T @ U.T

    if method == "similarity":
        scale_factor = np.sum(S) / (np.sum(pred_centered**2) + 1e-10)
    else:
        scale_factor = 1.0

    # Apply rotation (and scale for similarity) to rotation matrices in poses
    poses_aligned = poses_pred.copy()
    for i in range(poses_pred.shape[0]):
        # Rotate the rotation part
        rot_old = poses_pred[i, :3, :3]
        rot_new = R_opt @ rot_old
        if method == "similarity":
            rot_new = rot_new  # scale doesn't affect rotation

        # Set rotation
        poses_aligned[i, :3, :3] = rot_new

        # Set translation (aligned position - rotation * 0, since origin maps to centroid)
        # For similarity: t = centroid_gt - s * R * centroid_pred
        if method == "similarity":
            t_new = centroid_gt - scale_factor * (R_opt @ centroid_pred)
        else:
            t_new = centroid_gt - (R_opt @ centroid_pred)
        poses_aligned[i, :3, 3] = t_new
        poses_aligned[i, 3, :] = np.array([0, 0, 0, 1])

    return poses_aligned


def compute_pose_metrics(
    poses_pred: Union[torch.Tensor, np.ndarray],
    poses_gt: Union[torch.Tensor, np.ndarray],
    scale_aligned: bool = True,
    pose_convention: str = "auto",
) -> Dict[str, float]:
    """Compute all pose accuracy metrics.

    Convenience function that computes ATE RMSE and rotation error together.

    Args:
        poses_pred: Predicted camera poses, shape [N, 4, 4].
        poses_gt: Ground truth camera poses, shape [N, 4, 4].
        scale_aligned: If True, use similarity transform (with scale) for ATE alignment.
            Default: True.

    Returns:
        Dictionary with keys:
            - 'ate': ATE RMSE in meters (float)
            - 'ate_rmse': Same as 'ate' (for compatibility)
            - 'ate_mean': Mean ATE in meters (float)
            - 'ate_median': Median ATE in meters (float)
            - 'ate_std': Standard deviation of ATE in meters (float)
            - 'rotation_error_avg': Average rotation error in degrees (float)
            - 'rotation_error_median': Median rotation error in degrees (float)
            - 'rotation_error_std': Standard deviation of rotation error in degrees (float)
            - 'num_poses': Number of poses (int)

    Example:
        >>> metrics = compute_pose_metrics(pred_poses, gt_poses)
        >>> print(f"ATE: {metrics['ate']:.4f} m, Rotation: {metrics['rotation_error_avg']:.2f} deg")
    """
    # Convert to numpy
    if isinstance(poses_pred, torch.Tensor):
        poses_pred_np = poses_pred.detach().cpu().numpy()
    else:
        poses_pred_np = poses_pred
    if isinstance(poses_gt, torch.Tensor):
        poses_gt_np = poses_gt.detach().cpu().numpy()
    else:
        poses_gt_np = poses_gt

    # ATE
    ate_rmse, ate_per_frame = compute_camera_ate(
        poses_pred,
        poses_gt,
        scale_aligned=scale_aligned,
        pose_convention=pose_convention,
    )

    # Rotation error should be measured after the same global pose alignment used
    # for trajectory comparison; otherwise a consistent global frame offset can
    # inflate all rotations while ATE remains low.
    align_method = "similarity" if scale_aligned else "rigid"
    poses_pred_aligned = align_poses_procrustes(
        poses_pred,
        poses_gt,
        method=align_method,
        pose_convention=pose_convention,
    )
    rot_err_avg, rot_per_frame = compute_rotation_error(poses_pred_aligned, poses_gt)

    num_poses = poses_pred_np.shape[0]

    return {
        "ate": ate_rmse,
        "ate_rmse": ate_rmse,
        "ate_mean": float(np.mean(ate_per_frame)),
        "ate_median": float(np.median(ate_per_frame)),
        "ate_std": float(np.std(ate_per_frame)),
        "ate_max": float(np.max(ate_per_frame)),
        "rotation_error_avg": rot_err_avg,
        "rotation_error_median": float(np.median(rot_per_frame)),
        "rotation_error_std": float(np.std(rot_per_frame)),
        "rotation_error_max": float(np.max(rot_per_frame)),
        "num_poses": num_poses,
    }
