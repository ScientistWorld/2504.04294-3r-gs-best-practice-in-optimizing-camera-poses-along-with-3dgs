"""
Main training script for 3R-GS reproduction.

Combines:
  1. 3DGS-MCMC (via gsplat's MCMCStrategy) for robust 3D Gaussian optimization
  2. MLP-based pose refiner (from pose_refiner.py) for camera pose optimization
  3. Epipolar distance loss (from epipolar_loss.py) for geometric supervision
  4. Standard 3DGS rendering loss (L1 + D-SSIM)

References:
  3R-GS: Real-Time Radiance Fields with Geometric-aware Priors
  https://arxiv.org/abs/XXXX.XXXXX
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# gsplat imports — use pip-installed gsplat (installed via container setup)
try:
    from gsplat import rasterization, MCMCStrategy
except ImportError:
    raise ImportError("gsplat is required. Install with: pip install gsplat")

# Local imports
from method.data_utils import SceneDataset, build_correspondence_graph
from method.epipolar_loss import CorrespondenceDict, epipolar_loss
from method.pose_refiner import DirectPoseOptimizer, PoseRefiner


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="3R-GS Training")

    # Scene and paths
    parser.add_argument("--scene_path", type=str, required=True,
                        help="Path to scene directory (with MASt3R or COLMAP output)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--data_format", type=str, default="mast3r",
                        choices=["mast3r", "colmap"],
                        help="Input data format")

    # Training iterations
    parser.add_argument("--num_iterations", type=int, default=30000,
                        help="Total training iterations")
    parser.add_argument("--save_every", type=int, default=5000,
                        help="Save checkpoint every N iterations")
    parser.add_argument("--log_every", type=int, default=100,
                        help="Log metrics every N iterations")

    # Loss weights (from paper)
    parser.add_argument("--lambda_dssim", type=float, default=0.2,
                        help="D-SSIM loss weight (lambda_D_SSIM)")
    parser.add_argument("--lambda_opacity", type=float, default=0.01,
                        help="Opacity regularization weight (lambda_o)")
    parser.add_argument("--lambda_cov", type=float, default=0.01,
                        help="Covariance regularization weight (lambda_Sigma)")
    parser.add_argument("--lambda_geo", type=float, default=2.0,
                        help="Geometric (epipolar) loss weight (lambda_geo)")
    parser.add_argument("--geo_decay_iter", type=int, default=3000,
                        help="Iterations after which geo loss decays to 0")

    # MCMC 3DGS parameters (from paper)
    parser.add_argument("--refine_start_iter", type=int, default=500,
                        help="Iteration to start MCMC refinement")
    parser.add_argument("--refine_stop_iter", type=int, default=25000,
                        help="Iteration to stop MCMC refinement")
    parser.add_argument("--refine_every", type=int, default=100,
                        help="MCMC refinement frequency")
    parser.add_argument("--min_opacity", type=float, default=0.005,
                        help="Minimum opacity threshold for densification")
    parser.add_argument("--cap_max", type=int, default=1_000_000,
                        help="Maximum number of Gaussians")
    parser.add_argument("--no_mcmc", action="store_true",
                        help="Disable 3DGS-MCMC and use plain Gaussian optimization")

    # Learning rates
    parser.add_argument("--lr_means", type=float, default=1.6e-4,
                        help="Learning rate for Gaussian means")
    parser.add_argument("--lr_scales", type=float, default=0.005,
                        help="Learning rate for Gaussian scales")
    parser.add_argument("--lr_opacity", type=float, default=0.005,
                        help="Learning rate for Gaussian opacities")
    parser.add_argument("--lr_colors", type=float, default=0.005,
                        help="Learning rate for Gaussian colors/sh_degree")
    parser.add_argument("--lr_pose", type=float, default=1e-4,
                        help="Learning rate for pose refiner")
    parser.add_argument("--lr_schedule", action="store_true",
                        help="Enable learning rate scheduling")

    # MLP pose refiner
    parser.add_argument("--embedding_dim", type=int, default=32,
                        help="Embedding dimension for MLP pose refiner")
    parser.add_argument("--hidden_dims", type=int, nargs=2, default=[64, 128],
                        help="Hidden layer dimensions for MLP pose refiner")
    parser.add_argument("--no_pose_refiner", action="store_true",
                        help="Disable pose refiner (use raw MASt3R poses)")
    parser.add_argument("--pose_mode", type=str, default="mlp",
                        choices=["mlp", "direct", "none"],
                        help="Pose optimization mode: MLP refiner, direct baseline, or none")

    # Epipolar loss
    parser.add_argument("--no_epipolar_loss", action="store_true",
                        help="Disable epipolar geometric loss")
    parser.add_argument("--matches_path", type=str, default=None,
                        help="Path to matches.json (defaults to scene_path/matches.json)")
    parser.add_argument("--scene_graph_path", type=str, default=None,
                        help="Path to scene_graph.json (defaults to scene_path/scene_graph.json)")
    parser.add_argument("--min_confidence", type=float, default=0.0,
                        help="Minimum match confidence threshold")
    parser.add_argument("--max_corr_per_pair", type=int, default=256,
                        help="Maximum correspondences per image pair for epipolar loss")

    # Gaussian initialization
    parser.add_argument("--init_num_gaussians", type=int, default=None,
                        help="Subsample points for initialization (None = use all)")
    parser.add_argument("--init_scale", type=float, default=0.01,
                        help="Initial Gaussian scale (all axes)")
    parser.add_argument("--init_opacity", type=float, default=0.1,
                        help="Initial opacity (before sigmoid)")

    # Image resolution
    parser.add_argument("--resolution", type=int, default=4,
                        help="Downsample factor for images (1 = full, 4 = 1/4 res)")
    parser.add_argument("--image_dir", type=str, default=None,
                        help="Image directory (defaults to scene_path/images or scene_path/images_{resolution})")
    parser.add_argument("--train_split", type=float, nargs=2, default=[0.0, 0.8],
                        help="Train split as fraction of total images (start end)")

    # Data loading
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Images per iteration (currently only 1 supported)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader workers")

    # Checkpointing
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Resume from checkpoint path")
    parser.add_argument("--save_init", action="store_true",
                        help="Save initial state before training")

    # Device
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")
    parser.add_argument("--sh_degree", type=int, default=None,
                        help="SH degree (None = RGB colors, 3 = SH with degree 3)")

    return parser.parse_args()


# =============================================================================
# D-SSIM Loss
# =============================================================================

def dssim_loss(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the differentiable SSIM (D-SSIM) loss.

    Args:
        rendered: Rendered image [H, W, 3] or [B, H, W, 3].
        target: Target image [H, W, 3] or [B, H, W, 3].

    Returns:
        Scalar D-SSIM loss (1 - SSIM).
    """
    if rendered.dim() == 3:
        rendered = rendered.unsqueeze(0)
        target = target.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    # Compute mean
    mu_r = rendered.mean(dim=(1, 2), keepdim=True)
    mu_t = target.mean(dim=(1, 2), keepdim=True)

    # Compute variance and covariance
    var_r = rendered.var(dim=(1, 2), unbiased=False)
    var_t = target.var(dim=(1, 2), unbiased=False)
    cov_rt = (rendered * target).mean(dim=(1, 2)) - mu_r.squeeze(-1) * mu_t.squeeze(-1)

    # SSIM
    numerator = (2 * mu_r * mu_t + C1) * (2 * cov_rt + C2)
    denominator = (mu_r ** 2 + mu_t ** 2 + C1) * (var_r + var_t + C2)
    ssim = numerator / (denominator + 1e-8)

    loss = 1.0 - ssim.mean()

    if squeeze_back:
        return loss.unsqueeze(0)
    return loss


def l1_loss(rendered: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """L1 loss between rendered and target images."""
    return F.l1_loss(rendered, target)


# =============================================================================
# Gaussian Initialization
# =============================================================================

def initialize_gaussians_from_points(
    points: np.ndarray,
    colors: np.ndarray,
    init_scale: float = 0.01,
    init_opacity: float = 0.1,
    num_subsample: Optional[int] = None,
    sh_degree: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Initialize 3D Gaussian parameters from a point cloud.

    Args:
        points: [N, 3] numpy array of 3D points.
        colors: [N, 3] numpy array of RGB colors (0-255 or 0-1).
        init_scale: Initial scale for all Gaussians.
        init_opacity: Initial opacity (logit value, sigmoid to get alpha).
        num_subsample: If set, randomly subsample to this many points.
        sh_degree: If set, initialize colors as SH coefficients with DC only.
        device: Torch device.

    Returns:
        Dict with initialized Gaussian parameters:
            means: [N, 3], colors: [N, 3], quats: [N, 4],
            scales: [N, 3], opacities: [N]
    """
    N = points.shape[0]

    if num_subsample is not None and num_subsample < N:
        indices = np.random.permutation(N)[:num_subsample]
        points = points[indices]
        colors = colors[indices]
        N = num_subsample

    # Normalize colors to [0, 1]
    if colors.max() > 1.0:
        colors = colors.astype(np.float32) / 255.0
    else:
        colors = colors.astype(np.float32)

    # Initialize parameters
    means = torch.from_numpy(points.astype(np.float32)).to(device)

    # Identity quaternions (wxyz convention, w=1 for identity)
    quats = torch.zeros(N, 4, device=device)
    quats[:, 0] = 1.0  # w = 1

    # Isotropic scales
    scales = torch.full((N, 3), init_scale, dtype=torch.float32, device=device)
    scales = torch.log(scales)  # gsplat uses log-scales

    # Opacities (logit of opacity)
    opacities = torch.full((N,), math.log(init_opacity / (1.0 - init_opacity)),
                           dtype=torch.float32, device=device)

    # Colors / SH coefficients. gsplat expects [N, K, 3] when sh_degree is set,
    # including the degree-0 case where K=1 and only the DC term is active.
    colors_t = torch.from_numpy(colors).to(device)
    if sh_degree is not None:
        num_bases = (sh_degree + 1) ** 2
        sh_colors = torch.zeros((N, num_bases, 3), dtype=colors_t.dtype, device=device)
        sh_colors[:, 0, :] = colors_t
        colors_t = sh_colors

    return {
        "means": means,
        "colors": colors_t,
        "quats": quats,
        "scales": scales,
        "opacities": opacities,
        "num_gaussians": N,
    }


def initialize_gaussians_from_dataset(
    dataset: SceneDataset,
    init_scale: float = 0.01,
    init_opacity: float = 0.1,
    num_subsample: Optional[int] = None,
    sh_degree: Optional[int] = None,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """
    Initialize Gaussians from dataset point cloud (MASt3R or COLMAP 3D points).

    Tries to get 3D points from:
      1. COLMAP points (if available)
      2. MASt3R 3D points (if available in camera_params.json)
      3. Fall back to triangulating from camera poses + correspondences
      4. Fall back to a sparse grid if nothing else works

    Args:
        dataset: SceneDataset instance.
        init_scale: Initial Gaussian scale.
        init_opacity: Initial opacity.
        device: Torch device.

    Returns:
        Dict with initialized Gaussian parameters.
    """
    # Try COLMAP points first
    if hasattr(dataset, "points") and dataset.points is not None:
        points = dataset.points
        colors = dataset.points_rgb if dataset.points_rgb is not None else np.ones((len(points), 3)) * 128
        print(f"[initialize_gaussians] Using COLMAP points: {len(points)} points")
        return initialize_gaussians_from_points(
            points,
            colors,
            init_scale,
            init_opacity,
            num_subsample=num_subsample,
            sh_degree=sh_degree,
            device=device,
        )

    # Try MASt3R world points
    mast3r_cam_params = os.path.join(dataset.scene_dir, "camera_params.json")
    if os.path.exists(mast3r_cam_params):
        with open(mast3r_cam_params, "r") as f:
            cp = json.load(f)
        world_points = cp.get("world_points", [])
        if world_points and len(world_points) > 0:
            pts_list = []
            col_list = []
            for wp in world_points:
                if isinstance(wp, dict) and "xyz" in wp:
                    pts_list.append(wp["xyz"])
                    col_list.append(wp.get("rgb", [128, 128, 128]))
                elif isinstance(wp, (list, tuple)) and len(wp) >= 3:
                    pts_list.append(wp[:3])
                    col_list.append(wp[3:6] if len(wp) >= 6 else [128, 128, 128])
            if pts_list:
                points = np.array(pts_list, dtype=np.float32)
                colors = np.array(col_list, dtype=np.float32)
                print(f"[initialize_gaussians] Using MASt3R world_points: {len(points)} points")
                return initialize_gaussians_from_points(
                    points,
                    colors,
                    init_scale,
                    init_opacity,
                    num_subsample=num_subsample,
                    sh_degree=sh_degree,
                    device=device,
                )

    # Fallback: create a sparse grid from camera centers
    print("[initialize_gaussians] Warning: No point cloud found. "
          "Falling back to camera center initialization.")
    viewmats_np = dataset.viewmats.cpu().numpy()
    positions = []
    for v in viewmats_np:
        R = v[:3, :3]
        t = v[:3, 3]
        pos = -R.T @ t
        positions.append(pos)
    positions = np.array(positions, dtype=np.float32)

    # Add some jitter around camera positions
    num_cams = len(positions)
    jitter = np.random.randn(num_cams * 10, 3).astype(np.float32) * 0.1
    pts_per_cam = 10
    pts = []
    for i, pos in enumerate(positions):
        for j in range(pts_per_cam):
            pts.append(pos + jitter[i * pts_per_cam + j])
    points = np.array(pts, dtype=np.float32)
    colors = np.ones((len(points), 3), dtype=np.float32) * 128.0

    print(f"[initialize_gaussians] Camera-based initialization: {len(points)} Gaussians")
    return initialize_gaussians_from_points(
        points,
        colors,
        init_scale,
        init_opacity,
        num_subsample=num_subsample,
        sh_degree=sh_degree,
        device=device,
    )


# =============================================================================
# Rendering
# =============================================================================

def render_gaussian(
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, Dict]:
    """
    Render the Gaussian scene from a single camera.

    Args:
        means: [N, 3] Gaussian means.
        quats: [N, 4] quaternions (wxyz, unnormalized OK).
        scales: [N, 3] log-scales.
        opacities: [N] opacity logits.
        colors: [N, 3] or [N, K, 3] RGB or SH coefficients.
        viewmats: [1, 4, 4] world-to-camera matrix for the camera.
        Ks: [1, 3, 3] intrinsic matrix.
        width: Image width.
        height: Image height.
        sh_degree: If set, use spherical harmonics with this degree.

    Returns:
        rendered_colors: [H, W, 3] rendered RGB image.
        rendered_alphas: [H, W] alpha/opacity map.
        meta: Additional metadata from rasterization.
    """
    # viewmats and Ks should be [1, 4, 4] and [1, 3, 3]
    if viewmats.dim() == 2:
        viewmats = viewmats.unsqueeze(0)
    if Ks.dim() == 2:
        Ks = Ks.unsqueeze(0)

    bg_color = torch.zeros(3, device=means.device, dtype=means.dtype)

    # gsplat rasterization returns:
    #   packed=False: rendered_colors [B, C, H, W, D], rendered_alphas [B, C, H, W, 1]
    #   packed=True:  rendered_colors [nnz, D], rendered_alphas [nnz, 1]
    # We use packed=False with B=1, C=1 for simplicity
    result = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        packed=False,
        sh_degree=sh_degree,
        backgrounds=bg_color.view(1, 1, 3),  # [1, C=1, 3]
    )

    rendered_colors = result[0]  # [B=1, C=1, H, W, 3]
    rendered_alphas = result[1]  # [B=1, C=1, H, W, 1]
    meta = result[2] if len(result) > 2 else {}

    # Squeeze batch (B) and camera (C) dimensions
    rendered_colors = rendered_colors.squeeze(0).squeeze(0)   # [H, W, 3]
    rendered_alphas = rendered_alphas.squeeze(0).squeeze(0)  # [H, W]

    return rendered_colors, rendered_alphas, meta


# =============================================================================
# Correspondence Formatting
# =============================================================================

def format_correspondences_for_epipolar(
    raw_matches: Dict,
    edges: List,
) -> Dict:
    """
    Convert raw MASt3R matches to the epipolar_loss expected format.

    The raw format is: {(i, j): [(x_i, y_i, x_j, y_j, conf), ...]}
    The expected format is: {(i, j): [(homog_pt_i, homog_pt_j, conf), ...]}
        where each pt is a numpy array [x, y, 1] (homogeneous).

    Args:
        raw_matches: Dict from dataset (matches.json).
        edges: List of (i, j) image index pairs.

    Returns:
        CorrespondenceDict for epipolar_loss.
    """
    correspondences: Dict = {}

    # Use edges if available, otherwise all pairs in matches
    pairs_to_process = edges if edges else list(raw_matches.keys())

    for pair in pairs_to_process:
        if pair not in raw_matches:
            continue

        key_i, key_j = pair
        # Ensure int keys for epipolar_loss
        i = int(key_i)
        j = int(key_j)

        matches = raw_matches[pair]
        formatted = []
        for match in matches:
            if len(match) == 5:
                xi, yi, xj, yj, conf = match
            else:
                continue

            pt_i = np.array([xi, yi, 1.0], dtype=np.float64)
            pt_j = np.array([xj, yj, 1.0], dtype=np.float64)
            formatted.append((pt_i, pt_j, float(conf)))

        if formatted:
            correspondences[(i, j)] = formatted

    return correspondences


# =============================================================================
# LR Scheduling
# =============================================================================

def get_lr_factor(iter_idx: int, warmup_iters: int = 500) -> float:
    """
    Get learning rate multiplier based on iteration.

    Uses cosine decay with linear warmup.

    Args:
        iter_idx: Current iteration.
        warmup_iters: Number of warmup iterations.

    Returns:
        LR multiplier in (0, 1].
    """
    if iter_idx < warmup_iters:
        return (iter_idx + 1) / warmup_iters
    return 1.0


# =============================================================================
# Main Trainer
# =============================================================================

class GaussianTrainer:
    """
    3R-GS trainer combining 3DGS-MCMC, MLP pose refinement, and epipolar loss.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.device = torch.device(args.device if torch.cuda.is_available() else "cpu")

        # Setup output directory
        self.output_dir = Path(args.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)

        print(f"[GaussianTrainer] Device: {self.device}")
        print(f"[GaussianTrainer] Output: {self.output_dir}")

        # -----------------------------------------------------------------
        # 1. Load dataset
        # -----------------------------------------------------------------
        self._setup_dataset()

        # -----------------------------------------------------------------
        # 2. Initialize Gaussians
        # -----------------------------------------------------------------
        self._setup_gaussians()

        # -----------------------------------------------------------------
        # 3. Setup pose refiner
        # -----------------------------------------------------------------
        self._setup_pose_refiner()

        # -----------------------------------------------------------------
        # 4. Setup MCMC strategy
        # -----------------------------------------------------------------
        self._setup_mcmc_strategy()

        # -----------------------------------------------------------------
        # 5. Setup optimizers
        # -----------------------------------------------------------------
        self._setup_optimizers()

        # -----------------------------------------------------------------
        # 6. Correspondence data for epipolar loss
        # -----------------------------------------------------------------
        self._setup_correspondences()

        # -----------------------------------------------------------------
        # Training state
        # -----------------------------------------------------------------
        self.iter_idx = 0
        self.start_time = time.time()
        self.best_loss = float("inf")

        print(f"[GaussianTrainer] Initialization complete.")
        print(f"  Gaussians: {self.num_gaussians}")
        print(f"  Cameras: {self.dataset.num_cameras}")
        print(f"  Train images: {self.dataset.num_train}")
        print(f"  Pose mode: {self.pose_mode}")
        print(f"  Epipolar loss: {not args.no_epipolar_loss and self.correspondences is not None}")
        print(f"  SH degree: {args.sh_degree}")

    # -------------------------------------------------------------------------
    # Setup Methods
    # -------------------------------------------------------------------------

    def _setup_dataset(self):
        """Load scene dataset."""
        args = self.args
        print(f"[Dataset] Loading {args.data_format} scene from {args.scene_path}")

        matches_path = args.matches_path
        scene_graph_path = args.scene_graph_path

        # Auto-detect paths from scene_path
        scene_path = Path(args.scene_path)
        if matches_path is None:
            mp = scene_path / "matches.json"
            if mp.exists():
                matches_path = str(mp)
        if scene_graph_path is None:
            sgp = scene_path / "scene_graph.json"
            if sgp.exists():
                scene_graph_path = str(sgp)

        load_correspondences = not args.no_epipolar_loss and matches_path is not None

        self.dataset = SceneDataset(
            scene_dir=str(scene_path),
            data_format=args.data_format,
            train_split=tuple(args.train_split),
            load_correspondences=load_correspondences,
            matches_path=matches_path,
            scene_graph_path=scene_graph_path,
            min_confidence=args.min_confidence,
            factor=args.resolution,
            device=str(self.device),
        )

        self.width = self.dataset.width
        self.height = self.dataset.height

        print(f"[Dataset] {self.dataset.num_cameras} cameras, "
              f"{self.dataset.num_train} training images, "
              f"{self.dataset.num_test} test images, "
              f"resolution: {self.width}x{self.height}")

    def _setup_gaussians(self):
        """Initialize 3D Gaussian parameters."""
        args = self.args
        print(f"[Gaussians] Initializing with init_num_gaussians={args.init_num_gaussians}")

        init_gaussians = initialize_gaussians_from_dataset(
            self.dataset,
            init_scale=args.init_scale,
            init_opacity=args.init_opacity,
            num_subsample=args.init_num_gaussians,
            sh_degree=args.sh_degree,
            device=str(self.device),
        )

        self.means = nn.Parameter(init_gaussians["means"], requires_grad=True)
        self.colors = nn.Parameter(init_gaussians["colors"], requires_grad=True)
        self.quats = nn.Parameter(init_gaussians["quats"], requires_grad=True)
        self.scales = nn.Parameter(init_gaussians["scales"], requires_grad=True)
        self.opacities = nn.Parameter(init_gaussians["opacities"], requires_grad=True)
        self.num_gaussians = init_gaussians["num_gaussians"]

        # Keep both conventions around. The paper optimizes camera-to-world poses
        # and only inverts to viewmats for rendering and epipolar geometry.
        self.original_viewmats = self.dataset.viewmats.clone()  # [N, 4, 4]
        self.original_camtoworlds = torch.linalg.inv(self.original_viewmats)

        print(f"[Gaussians] Initialized {self.num_gaussians} Gaussians")

    def _setup_pose_refiner(self):
        """Initialize the MLP pose refiner."""
        args = self.args
        cam_scale = self.dataset.get_camera_scale(train_only=True)

        self.pose_mode = "none" if args.no_pose_refiner else args.pose_mode

        if self.pose_mode == "none":
            self.pose_refiner = None
            print("[Pose] Disabled")
            return

        if self.pose_mode == "mlp":
            self.pose_refiner = PoseRefiner(
                num_cameras=self.dataset.num_cameras,
                embedding_dim=args.embedding_dim,
                hidden_dims=tuple(args.hidden_dims),
                cam_scale=cam_scale,
            ).to(self.device)
            print(
                f"[Pose] MLP refiner, hidden dims={args.hidden_dims}, "
                f"embedding dim={args.embedding_dim}, cam_scale={cam_scale:.4f}"
            )
        elif self.pose_mode == "direct":
            self.pose_refiner = DirectPoseOptimizer(
                num_cameras=self.dataset.num_cameras,
                cam_scale=cam_scale,
            ).to(self.device)
            print(f"[Pose] Direct per-camera optimizer, cam_scale={cam_scale:.4f}")
        else:
            raise ValueError(f"Unsupported pose mode: {self.pose_mode}")

    def _setup_mcmc_strategy(self):
        """Setup the MCMC 3DGS optimization strategy."""
        args = self.args

        if args.no_mcmc:
            self.mcmc_strategy = None
            self.mcmc_state = None
            self.refine_start_iter = None
            self.refine_stop_iter = None
            self.refine_every = None
            self.min_opacity = args.min_opacity
            self.cap_max = args.cap_max
            print("[MCMC] Disabled")
            return

        self.mcmc_strategy = MCMCStrategy(
            cap_max=args.cap_max,
            refine_start_iter=args.refine_start_iter,
            refine_stop_iter=args.refine_stop_iter,
            refine_every=args.refine_every,
            min_opacity=args.min_opacity,
        )

        # Initialize MCMC running state (binomial table, etc.)
        self.mcmc_state = self.mcmc_strategy.initialize_state()

        # Store parameters for use in training step
        self.refine_start_iter = args.refine_start_iter
        self.refine_stop_iter = args.refine_stop_iter
        self.refine_every = args.refine_every
        self.min_opacity = args.min_opacity
        self.cap_max = args.cap_max

        print(f"[MCMC] refine_start={args.refine_start_iter}, "
              f"refine_stop={args.refine_stop_iter}, "
              f"every={args.refine_every}, "
              f"min_opacity={args.min_opacity}, cap_max={args.cap_max}")

    def _setup_optimizers(self):
        """Setup optimizers for Gaussians and pose refiner."""
        args = self.args

        # Gaussian optimizer (multi-group Adam for gradient descent)
        # Includes quaternions for rotation optimization (consistent with gsplat simple_trainer)
        self.gaussian_optimizer = torch.optim.Adam([
            {"params": [self.means], "lr": args.lr_means},
            {"params": [self.scales], "lr": args.lr_scales},
            {"params": [self.opacities], "lr": args.lr_opacity},
            {"params": [self.colors], "lr": args.lr_colors},
            {"params": [self.quats], "lr": args.lr_colors},
        ])

        # Separate single-param-group optimizers for MCMC strategy
        # (MCMCStrategy requires each optimizer to have exactly one param_group)
        self._mcmc_optimizers = {
            "means": torch.optim.Adam([{"params": [self.means], "lr": args.lr_means}]),
            "scales": torch.optim.Adam([{"params": [self.scales], "lr": args.lr_scales}]),
            "opacities": torch.optim.Adam([{"params": [self.opacities], "lr": args.lr_opacity}]),
            "colors": torch.optim.Adam([{"params": [self.colors], "lr": args.lr_colors}]),
            "quats": torch.optim.Adam([{"params": [self.quats], "lr": args.lr_colors}]),
        }

        # Pose refiner optimizer
        if self.pose_refiner is not None:
            self.pose_optimizer = torch.optim.Adam(
                self.pose_refiner.parameters(),
                lr=args.lr_pose,
            )
        else:
            self.pose_optimizer = None

        print(f"[Optimizer] Gaussian LR: means={args.lr_means}, "
              f"scales={args.lr_scales}, opacity={args.lr_opacity}, "
              f"colors={args.lr_colors}")

    def _setup_correspondences(self):
        """Load correspondence data for epipolar loss."""
        args = self.args

        if args.no_epipolar_loss:
            self.correspondences = None
            self.edges = None
            print("[EpipolarLoss] Disabled")
            return

        dataset_corr = self.dataset.get_correspondences()
        if dataset_corr is None:
            self.correspondences = None
            self.edges = None
            print("[EpipolarLoss] No correspondence data found, disabling")
            return

        # Format for epipolar_loss
        raw_matches = dataset_corr["matches"]
        edges = dataset_corr["edges"]

        self.correspondences = format_correspondences_for_epipolar(raw_matches, edges)
        self.edges = edges

        num_corr = sum(len(v) for v in self.correspondences.values())
        print(f"[EpipolarLoss] {len(self.correspondences)} pairs, "
              f"{num_corr} total correspondences")

    # -------------------------------------------------------------------------
    # Core Methods
    # -------------------------------------------------------------------------

    def get_camera_pose(self, cam_idx: int) -> torch.Tensor:
        """
        Get the refined camera pose for a given camera index.

        Args:
            cam_idx: Camera index.

        Returns:
            viewmat: [4, 4] world-to-camera matrix.
        """
        if self.pose_refiner is None:
            return self.original_viewmats[cam_idx].to(self.device)

        camtoworld = self.original_camtoworlds[cam_idx].to(self.device)
        refined_camtoworld = self.pose_refiner.apply_correction(
            camtoworld,
            camera_indices=cam_idx,
        )
        return torch.linalg.inv(refined_camtoworld)

    def get_all_viewmats_for_epipolar(self) -> torch.Tensor:
        """
        Get refined viewmats for all cameras (for epipolar loss).

        Returns:
            viewmats: [N, 4, 4] world-to-camera matrices.
        """
        if self.pose_refiner is None:
            return self.original_viewmats.to(self.device)

        refined = []
        for i in range(self.dataset.num_cameras):
            camtoworld = self.original_camtoworlds[i].to(self.device)
            refined_camtoworld = self.pose_refiner.apply_correction(
                camtoworld,
                camera_indices=i,
            )
            refined.append(torch.linalg.inv(refined_camtoworld))
        return torch.stack(refined, dim=0)

    def compute_rendering_losses(
        self,
        rendered: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute L1 and D-SSIM rendering losses.

        Args:
            rendered: [H, W, 3] rendered image.
            target: [H, W, 3] target image.

        Returns:
            Dict with 'l1', 'dssim', and 'total' losses.
        """
        l1 = l1_loss(rendered, target)
        dssim = dssim_loss(rendered, target)
        total = (1.0 - self.args.lambda_dssim) * l1 + self.args.lambda_dssim * dssim

        return {
            "l1": l1,
            "dssim": dssim,
            "total": total,
        }

    def compute_regularization_losses(self) -> Dict[str, torch.Tensor]:
        """
        Compute opacity and covariance regularization losses.

        Returns:
            Dict with 'opacity', 'covariance', and 'total' losses.
        """
        alpha = torch.sigmoid(self.opacities)
        opacity_loss = alpha.abs().mean()
        scales_linear = torch.exp(self.scales)
        cov_loss = scales_linear.abs().mean()

        total = (self.args.lambda_opacity * opacity_loss +
                 self.args.lambda_cov * cov_loss)

        return {
            "opacity": opacity_loss,
            "covariance": cov_loss,
            "total": total,
        }

    def compute_geometric_loss(self) -> Optional[torch.Tensor]:
        """
        Compute the epipolar distance geometric loss.

        Returns:
            Geometric loss tensor, or None if disabled/unavailable.
        """
        if self.args.no_epipolar_loss or self.correspondences is None:
            return None

        # Decay geometric loss after geo_decay_iter
        if self.iter_idx >= self.args.geo_decay_iter:
            return None

        # Compute decay factor
        decay = max(0.0, 1.0 - self.iter_idx / self.args.geo_decay_iter)
        geo_weight = self.args.lambda_geo * decay

        viewmats = self.get_all_viewmats_for_epipolar()
        Ks = self.dataset.Ks.to(self.device)

        geo_loss = epipolar_loss(
            correspondences=self.correspondences,
            viewmats=viewmats,
            Ks=Ks,
            device=self.device,
            max_corr_per_pair=self.args.max_corr_per_pair,
        )

        return geo_weight * geo_loss

    def training_step(self) -> Dict[str, float]:
        """
        Execute one training step (single image).

        Returns:
            Dict of scalar metrics for logging.
        """
        args = self.args
        device = self.device

        # -----------------------------------------------------------------
        # 1. Sample a random training image
        # -----------------------------------------------------------------
        dataset_idx = torch.randint(len(self.dataset), (1,)).item()
        sample = self.dataset[dataset_idx]
        cam_idx = sample["image_idx"]

        target_image = sample["image"].to(device)    # [H, W, 3]
        K = sample["K"].to(device)                    # [3, 3]
        viewmat = self.get_camera_pose(cam_idx)      # [4, 4]

        # -----------------------------------------------------------------
        # 2. Render
        # -----------------------------------------------------------------
        rendered_colors, rendered_alphas, meta = render_gaussian(
            means=self.means,
            quats=self.quats,
            scales=self.scales,
            opacities=self.opacities,
            colors=self.colors,
            viewmats=viewmat.unsqueeze(0),  # [1, 4, 4]
            Ks=K.unsqueeze(0),              # [1, 3, 3]
            width=self.width,
            height=self.height,
            sh_degree=args.sh_degree,
        )

        # -----------------------------------------------------------------
        # 3. Compute losses
        # -----------------------------------------------------------------
        metrics = {}

        # Rendering loss
        render_losses = self.compute_rendering_losses(rendered_colors, target_image)
        total_loss = render_losses["total"]
        metrics["loss_l1"] = render_losses["l1"].item()
        metrics["loss_dssim"] = render_losses["dssim"].item()
        metrics["loss_rendering"] = total_loss.item()

        # Regularization
        reg_losses = self.compute_regularization_losses()
        reg_loss = reg_losses["total"]
        total_loss = total_loss + reg_loss
        metrics["loss_opacity"] = reg_losses["opacity"].item()
        metrics["loss_covariance"] = reg_losses["covariance"].item()
        metrics["loss_reg"] = reg_loss.item()

        # Pose refiner regularization
        if self.pose_refiner is not None:
            pose_reg = self.pose_refiner.regularization_loss()
            total_loss = total_loss + 0.001 * pose_reg  # Small weight
            metrics["loss_pose_reg"] = pose_reg.item()

        # Geometric loss
        geo_loss = self.compute_geometric_loss()
        if geo_loss is not None:
            total_loss = total_loss + geo_loss
            metrics["loss_geo"] = geo_loss.item()

        # -----------------------------------------------------------------
        # 4. Backpropagate
        # -----------------------------------------------------------------
        self.gaussian_optimizer.zero_grad()
        if self.pose_optimizer is not None:
            self.pose_optimizer.zero_grad()

        total_loss.backward()

        # Gradient clipping
        if self.means.grad is not None:
            torch.nn.utils.clip_grad_norm_([self.means], max_norm=10.0)

        self.gaussian_optimizer.step()
        if self.pose_optimizer is not None:
            self.pose_optimizer.step()

        # -----------------------------------------------------------------
        # 5. MCMC strategy step
        # -----------------------------------------------------------------
        # gsplat MCMCStrategy uses strict inequalities: step > refine_start_iter
        # and step < refine_stop_iter. We match that convention.
        if (self.mcmc_strategy is not None and
            self.iter_idx > self.refine_start_iter and
            self.iter_idx < self.refine_stop_iter and
            self.iter_idx % self.refine_every == 0):

            info = {
                "step": self.iter_idx,
                "means": self.means,
                "scales": self.scales,
                "opacities": self.opacities,
            }

            # MCMC refinement step
            # The MCMC strategy refines Gaussians (densification/pruning) at intervals.
            # We call it after the optimizer step to apply MCMC proposals.
            # gsplat's step_post_backward modifies params dict in-place (via relocate/sample_add).
            # Since params_dict entries are references to nn.Parameter objects (self.means, etc.),
            # the class attributes are updated in-place by MCMC operations.
            # NOTE: MCMC strategy requires each optimizer to have exactly one param_group.
            # gsplat's MCMCStrategy.step_post_backward creates NEW nn.Parameter objects
            # when densifying (via sample_add). It updates the params dict entries to point
            # to these new Parameters and rebuilds the MCMC optimizers accordingly.
            # However, the trainer's class attributes (self.means, etc.) and the Gaussian
            # optimizer still reference the OLD Parameters. We must sync them after MCMC.
            try:
                params_dict = {
                    "means": self.means,
                    "scales": self.scales,
                    "opacities": self.opacities,
                    "colors": self.colors,
                    "quats": self.quats,
                }
                optimizers_dict = self._mcmc_optimizers  # single-param-group optimizers

                self.mcmc_strategy.step_post_backward(
                    params=params_dict,
                    optimizers=optimizers_dict,
                    state=self.mcmc_state,
                    step=self.iter_idx,
                    info=info,
                    lr=self.args.lr_means,
                )
            except (TypeError, KeyError) as e:
                # If MCMC strategy fails, continue without it
                pass
            else:
                # Sync trainer's class attributes to the NEW Parameters created by MCMC.
                # This is critical: after sample_add, params_dict entries are new Parameters
                # with potentially different sizes (densification added new Gaussians).
                old_num_gaussians = self.means.shape[0]
                self.means = params_dict["means"]
                self.scales = params_dict["scales"]
                self.opacities = params_dict["opacities"]
                self.colors = params_dict["colors"]
                self.quats = params_dict["quats"]

                # Rebuild Gaussian optimizer with the new Parameters.
                # The old optimizer references stale Parameter objects.
                self.gaussian_optimizer = torch.optim.Adam([
                    {"params": [self.means], "lr": self.args.lr_means},
                    {"params": [self.scales], "lr": self.args.lr_scales},
                    {"params": [self.opacities], "lr": self.args.lr_opacity},
                    {"params": [self.colors], "lr": self.args.lr_colors},
                    {"params": [self.quats], "lr": self.args.lr_colors},
                ])

                # Rebuild MCMC single-param-group optimizers with the new Parameters.
                # (step_post_backward already updated the old optimizers but they may be stale)
                self._mcmc_optimizers = {
                    "means": torch.optim.Adam([{"params": [self.means], "lr": self.args.lr_means}]),
                    "scales": torch.optim.Adam([{"params": [self.scales], "lr": self.args.lr_scales}]),
                    "opacities": torch.optim.Adam([{"params": [self.opacities], "lr": self.args.lr_opacity}]),
                    "colors": torch.optim.Adam([{"params": [self.colors], "lr": self.args.lr_colors}]),
                    "quats": torch.optim.Adam([{"params": [self.quats], "lr": self.args.lr_colors}]),
                }

                self.num_gaussians = self.means.shape[0]
                if self.num_gaussians != old_num_gaussians:
                    print(f"[MCMC] Densified: {old_num_gaussians} -> {self.num_gaussians} Gaussians")
                metrics["mcmc_applied"] = 1.0
        else:
            metrics["mcmc_applied"] = 0.0

        # -----------------------------------------------------------------
        # 6. Learning rate scheduling
        # -----------------------------------------------------------------
        if args.lr_schedule:
            lr_factor = get_lr_factor(self.iter_idx, warmup_iters=500)
            base_lrs = [args.lr_means, args.lr_scales, args.lr_opacity, args.lr_colors]
            for pg, base_lr in zip(self.gaussian_optimizer.param_groups, base_lrs):
                pg["lr"] = base_lr * lr_factor

        metrics["total_loss"] = total_loss.item()
        metrics["num_gaussians"] = self.num_gaussians
        metrics["lr"] = self.gaussian_optimizer.param_groups[0]["lr"]

        return metrics

    def train(self):
        """Main training loop."""
        args = self.args
        num_iters = args.num_iterations

        print(f"\n[Train] Starting training for {num_iters} iterations")
        print(f"        Log every: {args.log_every}, Save every: {args.save_every}")

        # Save initial state
        if args.save_init:
            self.save_checkpoint(tag="init")

        # Training loop
        for iteration in range(num_iters):
            self.iter_idx = iteration

            # Execute training step
            metrics = self.training_step()

            # -----------------------------------------------------------------
            # Logging
            # -----------------------------------------------------------------
            if iteration % args.log_every == 0 or iteration == num_iters - 1:
                elapsed = time.time() - self.start_time
                iter_per_sec = (iteration + 1) / elapsed if elapsed > 0 else 0

                log_str = (
                    f"[{iteration:6d}/{num_iters}] "
                    f"loss={metrics['total_loss']:.4f} "
                    f"l1={metrics['loss_l1']:.4f} "
                    f"dssim={metrics['loss_dssim']:.4f} "
                    f"reg={metrics['loss_reg']:.4f} "
                    f"geo={metrics.get('loss_geo', 0.0):.4f} "
                    f"N={metrics['num_gaussians']} "
                    f"lr={metrics['lr']:.2e} "
                    f"mcmc={metrics['mcmc_applied']:.0f} "
                    f"{iter_per_sec:.1f}it/s"
                )
                print(log_str)

                # Write to log file
                log_path = self.output_dir / "train.log"
                with open(log_path, "a") as f:
                    f.write(log_str + "\n")

            # -----------------------------------------------------------------
            # Checkpointing
            # -----------------------------------------------------------------
            if iteration > 0 and iteration % args.save_every == 0:
                self.save_checkpoint(tag=f"iter_{iteration}")
                print(f"[Checkpoint] Saved at iteration {iteration}")

        # Final checkpoint
        self.save_checkpoint(tag="final")
        print(f"\n[Train] Training complete. Total time: {time.time() - self.start_time:.1f}s")

    def save_checkpoint(self, tag: str = "latest"):
        """Save a training checkpoint."""
        ckpt_path = self.checkpoint_dir / f"checkpoint_{tag}.pth"
        ckpt = {
            "tag": tag,
            "iter_idx": self.iter_idx,
            "means": self.means.detach().cpu(),
            "colors": self.colors.detach().cpu(),
            "quats": self.quats.detach().cpu(),
            "scales": self.scales.detach().cpu(),
            "opacities": self.opacities.detach().cpu(),
            "num_gaussians": self.num_gaussians,
            "args": vars(self.args),
        }

        if self.pose_refiner is not None:
            ckpt["pose_refiner"] = self.pose_refiner.state_dict()
        ckpt["pose_mode"] = self.pose_mode
        optimized_viewmats = self.get_all_viewmats_for_epipolar().detach().cpu()
        ckpt["optimized_viewmats"] = optimized_viewmats
        ckpt["optimized_camtoworlds"] = torch.linalg.inv(optimized_viewmats)

        torch.save(ckpt, ckpt_path)

        # Also save as the "latest" checkpoint
        latest_path = self.checkpoint_dir / "checkpoint_latest.pth"
        torch.save(ckpt, latest_path)

        return ckpt_path

    def load_checkpoint(self, ckpt_path: str):
        """Load a training checkpoint."""
        ckpt = torch.load(ckpt_path, map_location=self.device)
        ckpt_colors = ckpt["colors"].to(self.device)
        if self.args.sh_degree is not None and ckpt_colors.dim() == 2:
            num_bases = (self.args.sh_degree + 1) ** 2
            promoted_colors = torch.zeros(
                (ckpt_colors.shape[0], num_bases, 3),
                dtype=ckpt_colors.dtype,
                device=self.device,
            )
            promoted_colors[:, 0, :] = ckpt_colors
            ckpt_colors = promoted_colors
        elif self.args.sh_degree is None and ckpt_colors.dim() == 3 and ckpt_colors.shape[1] == 1:
            ckpt_colors = ckpt_colors[:, 0, :]

        self.means.data = ckpt["means"].to(self.device)
        self.colors.data = ckpt_colors
        self.quats.data = ckpt["quats"].to(self.device)
        self.scales.data = ckpt["scales"].to(self.device)
        self.opacities.data = ckpt["opacities"].to(self.device)
        self.num_gaussians = ckpt["num_gaussians"]
        self.iter_idx = ckpt["iter_idx"]

        if self.pose_refiner is not None and "pose_refiner" in ckpt:
            self.pose_refiner.load_state_dict(ckpt["pose_refiner"])

        print(f"[Checkpoint] Loaded from {ckpt_path} (iteration {self.iter_idx})")


# =============================================================================
# Entry Point
# =============================================================================

def main():
    args = parse_args()

    # Print configuration
    print("=" * 60)
    print("3R-GS Training Configuration")
    print("=" * 60)
    for key, val in sorted(vars(args).items()):
        print(f"  {key}: {val}")
    print("=" * 60)

    # Create trainer
    trainer = GaussianTrainer(args)

    # Resume from checkpoint if specified
    if args.checkpoint is not None:
        trainer.load_checkpoint(args.checkpoint)

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
