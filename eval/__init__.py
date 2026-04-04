# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Evaluation package for 3D Gaussian Splatting reproduction.

Submodules:
    metrics: Image quality metrics (PSNR, SSIM, LPIPS)
    pose_metrics: Camera pose accuracy metrics (ATE, rotation error)
    evaluate_scene: Main evaluation script
"""

from eval.metrics import (
    LPIPSMetric,
    compute_image_metrics,
    psnr_metric,
    ssim_metric,
)
from eval.pose_metrics import (
    compute_camera_ate,
    compute_pose_metrics,
    compute_rotation_error,
    align_poses_procrustes,
)

__all__ = [
    # Metrics
    "LPIPSMetric",
    "compute_image_metrics",
    "psnr_metric",
    "ssim_metric",
    # Pose metrics
    "compute_camera_ate",
    "compute_pose_metrics",
    "compute_rotation_error",
    "align_poses_procrustes",
]
