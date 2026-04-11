"""
Pose optimization modules for 3R-GS reproduction.

This file implements two pose parameterizations used in the paper:
  1. An MLP-based global pose refiner driven by per-camera embeddings.
  2. A direct per-camera pose optimizer used for the naive joint-optimization
     baseline.
"""

import torch
import torch.nn as nn
import numpy as np


# ---------------------------------------------------------------------------
# 6D Rotation Representation (Zhou et al., CVPR 2019)
# ---------------------------------------------------------------------------

def rot_from_6d(rot_6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to a 3x3 rotation matrix.

    The 6D representation consists of the first two columns of a rotation matrix.
    The third column is computed as the cross product to enforce orthogonality.

    Args:
        rot_6d: Tensor of shape (..., 6) containing 6D rotation coordinates.

    Returns:
        Tensor of shape (..., 3, 3) containing rotation matrices.
    """
    a, b = rot_6d[..., :3], rot_6d[..., 3:]  # (..., 3) each

    # Normalize the first column
    a_norm = a / (a.norm(dim=-1, keepdim=True) + 1e-8)

    # Orthogonalize the second column relative to the first
    b_orthogonal = b - (a_norm * (a_norm * b).sum(dim=-1, keepdim=True))
    b_norm = b_orthogonal / (b_orthogonal.norm(dim=-1, keepdim=True) + 1e-8)

    # Third column via cross product
    c = torch.cross(a_norm, b_norm, dim=-1)

    # Stack into rotation matrix (columns: a_norm, b_norm, c)
    rot_mat = torch.stack([a_norm, b_norm, c], dim=-1)  # (..., 3, 3)

    return rot_mat


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotations to 3x3 rotation matrices."""
    theta = torch.linalg.norm(axis_angle, dim=-1, keepdim=True).clamp_min(1e-8)
    axis = axis_angle / theta

    x = axis[..., 0]
    y = axis[..., 1]
    z = axis[..., 2]
    zeros = torch.zeros_like(x)

    K = torch.stack([
        torch.stack([zeros, -z, y], dim=-1),
        torch.stack([z, zeros, -x], dim=-1),
        torch.stack([-y, x, zeros], dim=-1),
    ], dim=-2)

    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype)
    eye = eye.expand(axis_angle.shape[:-1] + (3, 3))
    sin_theta = torch.sin(theta)[..., None]
    cos_theta = torch.cos(theta)[..., None]
    return eye + sin_theta * K + (1.0 - cos_theta) * (K @ K)


def _resolve_camera_indices(
    camera_indices: torch.Tensor | int | None,
    batch_size: int,
    num_cameras: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize camera indices to a 1D long tensor."""
    if camera_indices is None:
        if batch_size == num_cameras:
            return torch.arange(num_cameras, device=device, dtype=torch.long)
        raise ValueError(
            "camera_indices must be provided for single-pose or partial-batch pose refinement."
        )

    if isinstance(camera_indices, int):
        camera_indices = torch.tensor([camera_indices], device=device, dtype=torch.long)
    elif not isinstance(camera_indices, torch.Tensor):
        camera_indices = torch.tensor(camera_indices, device=device, dtype=torch.long)
    else:
        camera_indices = camera_indices.to(device=device, dtype=torch.long).view(-1)

    if camera_indices.numel() != batch_size:
        raise ValueError(
            f"camera_indices has {camera_indices.numel()} entries, expected {batch_size}."
        )
    return camera_indices


# ---------------------------------------------------------------------------
# MLP Pose Refiner
# ---------------------------------------------------------------------------

class PoseRefiner(nn.Module):
    """
    MLP-based global pose refiner.

    Learns per-camera embeddings that are passed through a shared MLP to predict
    pose corrections (6D rotation + 3D translation). The corrected pose is:

        refined_T = T_original @ exp(Δr) + Δt

    where the rotation correction is applied as:
        R_corrected = R_original @ rot_from_6d(Δr)

    Attributes:
        num_cameras: Number of cameras.
        embedding_dim: Dimension of per-camera embeddings.
        embeddings: Learnable per-camera embeddings (num_cameras, embedding_dim).
    """

    def __init__(
        self,
        num_cameras: int,
        embedding_dim: int = 32,
        hidden_dims: tuple[int, int] = (64, 128),
        init_std: float = 0.01,
    ):
        """
        Args:
            num_cameras: Number of cameras to refine.
            embedding_dim: Dimension of each camera's learnable embedding.
            hidden_dims: Tuple of hidden layer sizes for the shared MLP.
            init_std: Standard deviation for embedding initialization.
        """
        super().__init__()

        self.num_cameras = num_cameras
        self.embedding_dim = embedding_dim

        # Per-camera learnable embeddings, initialized with small random values
        self.embeddings = nn.Parameter(
            torch.randn(num_cameras, embedding_dim) * init_std
        )

        # Shared MLP: z_i -> [Δr(6), Δt(3)]
        mlp_layers = []
        prev_dim = embedding_dim
        for hidden_dim in hidden_dims:
            mlp_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True),
            ])
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*mlp_layers)

        # Output layer: predicts 6D rotation + 3D translation
        # Zero-initialized for a stable zero-mean starting point
        self.output = nn.Linear(prev_dim, 9)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def get_pose_corrections(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute pose corrections for all cameras.

        Returns:
            Tuple of (Δr, Δt) where:
                Δr: 6D rotation correction, shape (num_cameras, 6)
                Δt: translation correction, shape (num_cameras, 3)
        """
        h = self.mlp(self.embeddings)           # (num_cameras, hidden_dim)
        delta = self.output(h)                    # (num_cameras, 9)
        delta_r = delta[..., :6]                  # (num_cameras, 6)
        delta_t = delta[..., 6:]                  # (num_cameras, 3)
        return delta_r, delta_t

    def apply_correction(
        self,
        T_original: torch.Tensor,
        camera_indices: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """
        Apply predicted corrections to a batch of original poses.

        The composition is:
            refined_T = T_original @ [exp(Δr) | Δt; 0 0 0 1]
        i.e., R_corrected = R_original @ rot_from_6d(Δr)
              t_corrected = R_original @ Δt + t_original

        Args:
            T_original: Original 4x4 pose matrices, shape (N, 4, 4) or (4, 4).
                        If shape is (4, 4), the same pose is used for all cameras.

        Returns:
            Refined 4x4 pose matrices, same shape as T_original.
        """
        # Support both single pose and batch
        single_pose = T_original.dim() == 2
        if single_pose:
            T_original = T_original.unsqueeze(0)  # (1, 4, 4)

        N = T_original.shape[0]
        device = T_original.device
        dtype = T_original.dtype
        camera_indices = _resolve_camera_indices(camera_indices, N, self.num_cameras, device)

        delta_r_all, delta_t_all = self.get_pose_corrections()
        delta_r = delta_r_all[camera_indices]
        delta_t = delta_t_all[camera_indices]

        # Extract rotation and translation from original poses
        R_orig = T_original[:, :3, :3]            # (N, 3, 3)
        t_orig = T_original[:, :3, 3]             # (N, 3)

        # Convert 6D rotation delta to 3x3 matrix
        # Flatten for the 6D converter, then reshape
        delta_r_flat = delta_r.view(-1, 6)
        R_delta = rot_from_6d(delta_r_flat)       # (N, 3, 3)

        # Compose rotations: R_corrected = R_orig @ R_delta
        R_corrected = torch.bmm(R_orig, R_delta)   # (N, 3, 3)

        # Compose translations: t_corrected = t_orig + R_orig @ Δt
        delta_t_expanded = delta_t.unsqueeze(-1)   # (N, 3, 1)
        t_delta_in_world = torch.bmm(R_orig, delta_t_expanded).squeeze(-1)  # (N, 3)
        t_corrected = t_orig + t_delta_in_world    # (N, 3)

        # Build refined 4x4 transformation matrices
        ones_col = torch.ones(N, 1, 1, device=device, dtype=dtype)
        refined_T = torch.cat([R_corrected, t_corrected.unsqueeze(-1)], dim=-1)  # (N, 3, 4)
        refined_T = torch.cat([refined_T, ones_col.expand(N, 1, 4)], dim=1)       # (N, 4, 4)

        if single_pose:
            refined_T = refined_T.squeeze(0)

        return refined_T

    def forward(self, T_original: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: apply corrections to original poses.

        Args:
            T_original: Original 4x4 pose matrices, shape (N, 4, 4) or (4, 4).

        Returns:
            Refined 4x4 pose matrices, same shape as T_original.
        """
        return self.apply_correction(T_original)

    def regularization_loss(self) -> torch.Tensor:
        """
        L2 regularization on camera embeddings to prevent drift.

        Returns:
            Scalar regularization loss.
        """
        return self.embeddings.pow(2).mean()


class DirectPoseOptimizer(nn.Module):
    """Direct per-camera pose optimization baseline from the paper."""

    def __init__(
        self,
        num_cameras: int,
        init_translation_std: float = 0.0,
        init_rotation_std: float = 0.0,
    ):
        super().__init__()
        self.num_cameras = num_cameras
        self.delta_translation = nn.Parameter(
            torch.randn(num_cameras, 3) * init_translation_std
        )
        self.delta_axis_angle = nn.Parameter(
            torch.randn(num_cameras, 3) * init_rotation_std
        )

    def apply_correction(
        self,
        T_original: torch.Tensor,
        camera_indices: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        single_pose = T_original.dim() == 2
        if single_pose:
            T_original = T_original.unsqueeze(0)

        N = T_original.shape[0]
        device = T_original.device
        dtype = T_original.dtype
        camera_indices = _resolve_camera_indices(camera_indices, N, self.num_cameras, device)

        delta_t = self.delta_translation[camera_indices].to(dtype=dtype)
        delta_rot = self.delta_axis_angle[camera_indices].to(dtype=dtype)

        R_orig = T_original[:, :3, :3]
        t_orig = T_original[:, :3, 3]
        R_delta = axis_angle_to_matrix(delta_rot)
        R_corrected = torch.bmm(R_orig, R_delta)
        t_corrected = t_orig + torch.bmm(R_orig, delta_t.unsqueeze(-1)).squeeze(-1)

        refined = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(N, 1, 1)
        refined[:, :3, :3] = R_corrected
        refined[:, :3, 3] = t_corrected

        if single_pose:
            return refined.squeeze(0)
        return refined

    def regularization_loss(self) -> torch.Tensor:
        return self.delta_translation.pow(2).mean() + self.delta_axis_angle.pow(2).mean()
