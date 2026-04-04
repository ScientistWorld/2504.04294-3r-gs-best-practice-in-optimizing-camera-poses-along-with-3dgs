"""
Rendering-free epipolar distance loss from the 3R-GS paper.

3R-GS: Real-Time Radiance Fields with Geometric-aware Priors
https://arxiv.org/abs/XXXX.XXXXX

This loss enforces geometric consistency between camera poses using pairwise
image correspondences from MASt3R-SfM. It does not require rendering.

The symmetric epipolar distance measures how well two 2D correspondences satisfy
the epipolar constraint defined by the relative camera pose. If the cameras and
correspondences are consistent, each point should lie on its expected epipolar
line in the other image.

Architecture:
    compute_fundamental_matrix(viewmat_n, viewmat_m, K_n, K_m) -> F
        Converts world-to-camera viewmats to fundamental matrix.

    symmetric_epipolar_distance(x, x_prime, F) -> float
        Returns d(x, x') = dist(x, F @ x') + dist(x', F^T @ x).

    epipolar_loss(correspondences, viewmats, Ks, device, max_corr_per_pair=256) -> scalar
        Top-level loss function over all image pairs.

Conventions:
    - gsplat uses world-to-camera matrices (viewmats): X_cam = R @ X_world + t
      where viewmat = [R | t; 0 0 0 1]
    - The essential matrix uses camera-to-world convention:
      E = [t]_x @ R  (relative rotation from cam_n to cam_m in cam_n frame)
    - Fundamental matrix: F = K_m^-T @ E @ K_n^-1
    - Correspondence format: (x_n, x_m, conf) where x are [2] or [3] homogeneous
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Dict, List, Tuple


# -----------------------------------------------------------------------------
# Type aliases
# -----------------------------------------------------------------------------
# Homogeneous 2D point: shape (3,)
Point2D = torch.Tensor
# Camera intrinsic: shape (3, 3)
KMatrix = torch.Tensor
# World-to-camera pose: shape (4, 4)
ViewMatrix = torch.Tensor
# Correspondence = (point_n, point_m, confidence), each as (3,) homogeneous
Correspondence = Tuple[Point2D, Point2D, float]
# Dict mapping (img_i, img_j) -> list of correspondences
CorrespondenceDict = Dict[Tuple[str, str], List[Correspondence]]


# -----------------------------------------------------------------------------
# 1. Fundamental matrix computation
# -----------------------------------------------------------------------------

def compute_fundamental_matrix(
    viewmat_n: ViewMatrix,
    viewmat_m: ViewMatrix,
    K_n: KMatrix,
    K_m: KMatrix,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute the fundamental matrix F from two world-to-camera poses and intrinsics.

    The fundamental matrix maps a point in image n to its epipolar line in image m:
        l_m = F @ x_n
    and vice versa:
        l_n = F^T @ x_m

    Camera convention used:
        - Input viewmats are world-to-camera: X_cam = R @ X_world + t
          where viewmat = [[R, t], [0, 0, 0, 1]]
        - Convert to camera-to-world for essential matrix computation:
          R_c2w = R_w2c^T, t_c2w = -R_w2c^T @ t_w2c

    Args:
        viewmat_n: World-to-camera matrix for image n, shape (4, 4).
                   viewmat[:3, :3] = R_n (rotation), viewmat[:3, 3] = t_n (translation)
        viewmat_m: World-to-camera matrix for image m, shape (4, 4).
        K_n: Intrinsic matrix for camera n, shape (3, 3).
        K_m: Intrinsic matrix for camera m, shape (3, 3).
        eps: Small value for numerical stability in cross-product.

    Returns:
        F: Fundamental matrix, shape (3, 3), rank-2.
    """
    # Extract rotation and translation from world-to-camera matrices.
    # viewmat = [R | t] means X_cam = R @ X_world + t
    R_n = viewmat_n[:3, :3]          # (3, 3)
    t_n = viewmat_n[:3, 3]           # (3,)
    R_m = viewmat_m[:3, :3]          # (3, 3)
    t_m = viewmat_m[:3, 3]           # (3,)

    # Convert to camera-to-world convention (needed for essential matrix).
    # R_c2w = R_w2c^T, t_c2w = -R_w2c^T @ t_w2c
    R_n_c2w = R_n.T
    t_n_c2w = -R_n.T @ t_n
    R_m_c2w = R_m.T
    t_m_c2w = -R_m.T @ t_m

    # Relative rotation from camera n to camera m (in camera-n frame).
    # R_nm maps points from cam-n coordinates to cam-m coordinates.
    # R_nm = R_m_c2w @ R_n_c2w^T  (but since R_c2w = R^T, this simplifies)
    # Actually, we want the rotation that takes a point from cam-n frame to cam-m frame.
    # In the camera-to-world convention:
    #   R_nm = R_m_c2w @ R_n_c2w^T
    # Since R_c2w = R^T:
    #   R_nm = R_m^T @ R_n
    R_nm = R_m.T @ R_n               # (3, 3) -- rotation from cam_n to cam_m

    # Relative translation from camera n to camera m (in camera-n frame).
    # t_nm is the position of camera m's origin expressed in camera-n frame.
    # t_nm = t_m_c2w - R_nm @ t_n_c2w
    # Since t_c2w = -R^T @ t_w2c:
    #   t_m_c2w = -R_m^T @ t_m
    #   t_n_c2w = -R_n^T @ t_n
    #   t_nm = -R_m^T @ t_m - R_m^T @ R_n @ R_n^T @ t_n
    #        = -R_m^T @ (t_m - R_nm @ t_n)          [using R_m^T @ R_n = R_nm^T]
    #        = R_m^T @ (R_nm @ t_n - t_m)            [flipping sign]
    #
    # Simplest from world-to-camera directly:
    #   t_nm = t_m - R_nm @ t_n  (all in world frame, R_nm rotates world frame vectors)
    # But we need t_nm in camera-n frame for the essential matrix.
    # Using: t_nm_cam_n = R_n @ t_nm_world
    #   t_nm_world = t_m - R_nm @ t_n
    #   t_nm_cam_n = R_n @ (t_m - R_nm @ t_n) = R_n @ t_m - R_n @ R_nm @ t_n
    #                                        = R_n @ t_m - R_m @ t_n        [since R_m = R_n @ R_nm]
    t_nm = R_n @ t_m - R_m @ t_n      # (3,) -- translation in camera-n frame

    # Build the essential matrix: E = [t_nm]_x @ R_nm
    # [t]_x is the skew-symmetric cross-product matrix:
    #   [t]_x @ v = t x v
    t_x = _skew_symmetric(t_nm)       # (3, 3)

    # Essential matrix: encodes relative pose between two camera centers.
    E = t_x @ R_nm                    # (3, 3)

    # Fundamental matrix: maps between image planes via intrinsics.
    # F = K_m^-T @ E @ K_n^-1
    K_n_inv = torch.linalg.inv(K_n)  # (3, 3)
    K_m_invT = torch.linalg.inv(K_m).T  # (3, 3)

    F = K_m_invT @ E @ K_n_inv        # (3, 3)

    # Enforce rank-2 constraint via SVD (optional but recommended).
    # The fundamental matrix should be rank 2. We can enforce this by setting
    # the smallest singular value to zero.
    # Note: For the loss computation, this is optional since the distance
    # formula is robust to small rank-2 violations. We include it for correctness.
    U, S, Vh = torch.linalg.svd(F)
    S[-1] = 0.0                        # Zero the smallest singular value
    F = U @ torch.diag(S) @ Vh

    return F


def _skew_symmetric(t: torch.Tensor) -> torch.Tensor:
    """
    Build the 3x3 skew-symmetric cross-product matrix for vector t.

    [t]_x = [[  0, -t_z,  t_y],
             [ t_z,   0, -t_x],
             [-t_y,  t_x,   0]]

    Properties:
        [t]_x @ v = t × v
        [t]_x is skew-symmetric: [t]_x^T = -[t]_x
        rank([t]_x) = 2 for non-zero t
    """
    # Build on the same device/dtype as input tensor to avoid device mismatch.
    zero = t.new_zeros(())
    return torch.stack([
        torch.stack([zero,   -t[2],   t[1]]),
        torch.stack([t[2],   zero,    -t[0]]),
        torch.stack([-t[1],  t[0],    zero]),
    ])


# -----------------------------------------------------------------------------
# 2. Symmetric epipolar distance
# -----------------------------------------------------------------------------

def symmetric_epipolar_distance(
    x: Point2D,
    x_prime: Point2D,
    F: torch.Tensor,
) -> torch.Tensor:
    """
    Compute the symmetric epipolar distance for a correspondence pair.

    The epipolar constraint states that a point x in image n and its
    correspondence x' in image m must satisfy:
        x'^T @ F @ x = 0

    This is equivalent to saying x' lies on the epipolar line l' = F @ x,
    and x lies on the epipolar line l = F^T @ x'.

    We measure how much this constraint is violated using the signed
    distance from each point to its corresponding epipolar line.

    Args:
        x: Point in image n, shape (3,) homogeneous [x, y, 1].
        x_prime: Corresponding point in image m, shape (3,) homogeneous.
        F: Fundamental matrix from camera n to camera m, shape (3, 3).

    Returns:
        d: Symmetric epipolar distance, scalar tensor.
           d = dist(x, F @ x') + dist(x', F^T @ x)
    """
    # Epipolar line in image m for point x in image n: l' = F @ x
    line_m = F @ x          # (3,) — line in image m (homogeneous: aX + bY + c = 0)
    # Epipolar line in image n for point x' in image m: l = F^T @ x'
    line_n = F.T @ x_prime  # (3,) — line in image n

    # Signed distance from x' to its epipolar line in image n (line_n).
    # For a homogeneous point p and line l = (a, b, c):
    #   signed_distance = (a*p_x + b*p_y + c*p_w) / sqrt(a^2 + b^2)
    # We use homogeneous coords: point x' = (x, y, 1), line = (a, b, c)
    #   dist_num = line_n @ x_prime
    #   dist_denom = sqrt(line_n[0]^2 + line_n[1]^2)  (ignore c component)
    denom_n = torch.sqrt(line_n[0] ** 2 + line_n[1] ** 2 + 1e-8)
    dist_n = torch.abs(line_n @ x_prime) / denom_n

    # Signed distance from x to its epipolar line in image m (line_m).
    denom_m = torch.sqrt(line_m[0] ** 2 + line_m[1] ** 2 + 1e-8)
    dist_m = torch.abs(line_m @ x) / denom_m

    # Symmetric distance: sum of both distances.
    d = dist_m + dist_n
    return d


# -----------------------------------------------------------------------------
# 3. Top-level epipolar loss
# -----------------------------------------------------------------------------

def epipolar_loss(
    correspondences: CorrespondenceDict,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    device: torch.device,
    max_corr_per_pair: int = 256,
) -> torch.Tensor:
    """
    Compute the rendering-free epipolar distance loss from 3R-GS.

    The loss enforces geometric consistency between camera poses using pairwise
    image correspondences from MASt3R-SfM.

    Loss formula (from the paper):
        L_geo = (1/|E|) * Σ_{(n,m)∈E} (1/|M^(n,m)|) * Σ_{(x,x')∈M^(n,m)} conf * d(x, x')

    where:
        E       = set of edges (image pairs) in the scene graph
        M^(n,m) = set of correspondences between images n and m
        conf    = correspondence confidence from MASt3R (normalized to [0, 1])
        d(x,x') = symmetric epipolar distance

    Args:
        correspondences: Dictionary mapping (img_i, img_j) -> list of
                         (point_i, point_j, conf) tuples.
                         - point_i: (3,) homogeneous coords [x, y, 1] in image i
                         - point_j: (3,) homogeneous coords [x, y, 1] in image j
                         - conf: float confidence in [0, 1]
                         Note: (i, j) pairs are directed; each undirected pair
                         may appear once (e.g. (0,1)) or twice (e.g. both (0,1)
                         and (1,0)). We handle both cases.
        viewmats: World-to-camera matrices, shape (N, 4, 4).
                  viewmats[n] = [[R_n, t_n], [0, 0, 0, 1]]
        Ks: Intrinsic matrices, shape (N, 3, 3).
        device: torch device for computation.
        max_corr_per_pair: Maximum correspondences to use per image pair.
                           MASt3R can produce thousands; the paper finds
                           ~100-500 are sufficient. Defaults to 256.

    Returns:
        loss: Scalar tensor normalized by number of image pairs.
    """
    pair_losses: List[torch.Tensor] = []
    num_pairs = 0

    # Iterate over all image pairs.
    for (idx_n, idx_m), matches in correspondences.items():

        # --- Handle string vs integer indices ---
        # Support both string keys ("0", "1") and integer keys (0, 1).
        if isinstance(idx_n, str):
            n = int(idx_n)
            m = int(idx_m)
        else:
            n = idx_n
            m = idx_m

        # --- Subsample correspondences ---
        num_corr = len(matches)
        if num_corr == 0:
            continue

        if num_corr > max_corr_per_pair:
            # Random subsample for efficiency (consistent with 3R-GS approach).
            indices = torch.randperm(num_corr, device=device)[:max_corr_per_pair]
            matches = [matches[i.item()] for i in indices]

        # --- Extract correspondences as tensors ---
        points_n_list: List[torch.Tensor] = []
        points_m_list: List[torch.Tensor] = []
        confs_list: List[torch.Tensor] = []

        for pt_n, pt_m, conf in matches:
            # Convert numpy or list to torch tensor on device.
            p_n = torch.as_tensor(pt_n, dtype=torch.float32, device=device)
            p_m = torch.as_tensor(pt_m, dtype=torch.float32, device=device)
            c = torch.as_tensor(conf, dtype=torch.float32, device=device)

            # Ensure homogeneous form (append 1 if missing).
            if p_n.shape[-1] == 2:
                p_n = torch.cat([p_n, p_n.new_ones(1)])
            if p_m.shape[-1] == 2:
                p_m = torch.cat([p_m, p_m.new_ones(1)])

            points_n_list.append(p_n)
            points_m_list.append(p_m)
            confs_list.append(c)

        points_n = torch.stack(points_n_list)    # (C, 3)
        points_m = torch.stack(points_m_list)    # (C, 3)
        confs = torch.stack(confs_list)           # (C,)

        # --- Compute fundamental matrix for this pair ---
        F_nm = compute_fundamental_matrix(
            viewmats[n], viewmats[m], Ks[n], Ks[m]
        )

        # --- Compute symmetric epipolar distance for each correspondence ---
        # dists: (C,) tensor of symmetric distances.
        dists = _symmetric_distances_batch(points_n, points_m, F_nm)  # (C,)

        # --- Compute weighted loss for this pair ---
        # Weight by confidence: higher confidence = more penalty for error.
        # Normalize confidences so they sum to the number of correspondences
        # (preserving the paper's "1/|M|" normalization with conf as multiplier).
        conf_sum = confs.sum() + 1e-8
        conf_normalized = confs / conf_sum
        weighted_dists = conf_normalized * dists  # (C,)

        # Pair loss = sum of weighted distances.
        # Normalize by number of correspondences (paper's 1/|M| factor).
        pair_loss = weighted_dists.sum() / float(len(matches))
        pair_losses.append(pair_loss)
        num_pairs += 1

    if num_pairs == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Global normalization: divide by number of edges (image pairs).
    total_loss = torch.stack(pair_losses).sum() / float(num_pairs)

    return total_loss


def _symmetric_distances_batch(
    points_n: torch.Tensor,
    points_m: torch.Tensor,
    F: torch.Tensor,
) -> torch.Tensor:
    """
    Compute symmetric epipolar distances for a batch of correspondences.

    Args:
        points_n: Points in image n, shape (C, 3) homogeneous.
        points_m: Corresponding points in image m, shape (C, 3) homogeneous.
        F: Fundamental matrix from n to m, shape (3, 3).

    Returns:
        dists: Symmetric distances, shape (C,).
    """
    # Epipolar lines: l' = F @ x (in image m), l = F^T @ x' (in image n).
    # Both shapes: (C, 3).
    lines_m = points_n @ F.T          # (C, 3) -- line in image m for each point in n
    lines_n = points_m @ F            # (C, 3) -- line in image n for each point in m

    # Signed distance to line for homogeneous points.
    # dist(p, l) = |l @ p| / ||(a, b)||
    # For line l = (a, b, c) and point p = (x, y, w):
    #   num = |a*x + b*y + c*w|
    #   denom = sqrt(a^2 + b^2)
    denom_m = torch.norm(lines_m[:, :2], dim=1) + 1e-8
    denom_n = torch.norm(lines_n[:, :2], dim=1) + 1e-8

    dist_m = torch.abs(torch.sum(lines_m * points_n, dim=1)) / denom_m
    dist_n = torch.abs(torch.sum(lines_n * points_m, dim=1)) / denom_n

    return dist_m + dist_n


# -----------------------------------------------------------------------------
# 4. Utility: build correspondence dict from MASt3R output
# -----------------------------------------------------------------------------

def build_correspondence_dict(
    mast3r_output: dict,
    scale_confidence: bool = True,
) -> CorrespondenceDict:
    """
    Build the correspondence dictionary from MASt3R-SfM output.

    MASt3R produces matches with the following key fields:
        conf: confidence score (higher = better)
        T: 4x4 world-to-camera pose for each image
        K: 3x3 intrinsic matrix for each image

    This utility formats those matches into the dict expected by epipolar_loss.

    Args:
        mast3r_output: Dict or object with 'matches' and optionally 'poses'.
                      Each match has: idx1, idx2, coords1, coords2, conf.
        scale_confidence: If True, normalize confidences to [0, 1] by dividing
                          by the max confidence in the batch.

    Returns:
        CorrespondenceDict: {(idx1, idx2): [(x1, x1, conf), ...], ...}
    """
    # Try to extract matches list from various MASt3R output formats.
    if hasattr(mast3r_output, 'matches'):
        raw_matches = mast3r_output.matches
    elif isinstance(mast3r_output, dict) and 'matches' in mast3r_output:
        raw_matches = mast3r_output['matches']
    else:
        raw_matches = mast3r_output

    correspondences: CorrespondenceDict = {}

    for match in raw_matches:
        # Extract indices and coordinates.
        idx1 = match.get('idx1') or match.get('i') or match.get('index1')
        idx2 = match.get('idx2') or match.get('j') or match.get('index2')
        coord1 = np.array(match.get('coords1') or match.get('points1'))
        coord2 = np.array(match.get('coords2') or match.get('points2'))
        conf = float(match.get('conf') or match.get('confidence') or 1.0)

        # Ensure homogeneous coordinates.
        def to_homogeneous(coord):
            coord = np.asarray(coord, dtype=np.float64)
            if coord.shape == (2,):
                return np.append(coord, 1.0)
            elif coord.ndim == 2:
                # Multiple points: shape (N, 2) -> (N, 3)
                ones = np.ones((coord.shape[0], 1), dtype=np.float64)
                return np.hstack([coord, ones])
            return coord

        coord1_h = to_homogeneous(coord1)
        coord2_h = to_homogeneous(coord2)

        # Handle batch vs single correspondences.
        if coord1_h.ndim == 2:
            # Multiple correspondences in one match entry.
            for c1, c2, c in zip(coord1_h, coord2_h, conf):
                key = (str(idx1), str(idx2))
                if key not in correspondences:
                    correspondences[key] = []
                correspondences[key].append((c1, c2, c))
        else:
            key = (str(idx1), str(idx2))
            if key not in correspondences:
                correspondences[key] = []
            correspondences[key].append((coord1_h, coord2_h, conf))

    # Scale confidences to [0, 1].
    if scale_confidence and correspondences:
        all_confs = [c for matches in correspondences.values()
                     for _, _, c in matches]
        if all_confs:
            max_conf = max(all_confs) if max(all_confs) > 0 else 1.0
            for key in correspondences:
                correspondences[key] = [
                    (p1, p2, c / max_conf) for p1, p2, c in correspondences[key]
                ]

    return correspondences


# -----------------------------------------------------------------------------
# 5. Wrapper compatible with standard Gaussian splatting training loops
# -----------------------------------------------------------------------------

class EpipolarLossModule(torch.nn.Module):
    """
    torch.nn.Module wrapper for epipolar_loss.

    Use this when integrating with standard training loops that expect
    a callable loss module.

    Example:
        criterion = EpipolarLossModule(
            correspondences=correspondences,
            Ks=Ks,
            max_corr_per_pair=256,
        )
        loss = criterion(viewmats)   # viewmats: (N, 4, 4)
    """

    def __init__(
        self,
        correspondences: CorrespondenceDict,
        Ks: torch.Tensor,
        max_corr_per_pair: int = 256,
    ):
        super().__init__()
        self.correspondences = correspondences
        self.Ks = Ks
        self.max_corr_per_pair = max_corr_per_pair

    def forward(self, viewmats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            viewmats: World-to-camera matrices, shape (N, 4, 4).
        Returns:
            Scalar epipolar loss.
        """
        return epipolar_loss(
            correspondences=self.correspondences,
            viewmats=viewmats,
            Ks=self.Ks,
            device=viewmats.device,
            max_corr_per_pair=self.max_corr_per_pair,
        )
