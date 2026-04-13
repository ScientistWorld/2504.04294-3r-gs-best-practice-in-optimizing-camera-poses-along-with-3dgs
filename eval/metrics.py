# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Image quality metrics for 3D Gaussian Splatting evaluation.

Provides:
- PSNR (Peak Signal-to-Noise Ratio)
- SSIM (Structural Similarity Index)
- LPIPS (Learned Perceptual Image Patch Similarity)

All metrics operate on images in [0, 1] range with shape [B, H, W, 3] or [H, W, 3].
LPIPS additionally uses the lpips library for perceptual similarity.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Union

# Optional dependency checks
try:
    import lpips as lpips_lib

    _LPIPS_AVAILABLE = True
except ImportError:
    _LPIPS_AVAILABLE = False

try:
    from skimage.metrics import structural_similarity

    _SKIMAGE_AVAILABLE = True
except ImportError:
    _SKIMAGE_AVAILABLE = False


class LPIPSMetric:
    """LPIPS perceptual similarity metric using the lpips library.

    LPIPS computes learned perceptual image patch similarity, which correlates
    better with human perception than pixel-level metrics like PSNR or SSIM.

    Args:
        net: Feature network to use. Options: 'alex' (default), 'vgg', 'squeeze'.
            'alex' is typically used in 3DGS papers.
        device: Device to run the model on. Defaults to 'cuda' if available.

    Example:
        >>> lpips_metric = LPIPSMetric(net='alex')
        >>> lpips_value = lpips_metric.compute(pred_images, gt_images)
        >>> # pred_images, gt_images: [B, H, W, 3] in [0, 1] range
    """

    def __init__(self, net: str = "alex", device: Optional[str] = None):
        if not _LPIPS_AVAILABLE:
            raise ImportError(
                "lpips library not installed. Install with: pip install lpips"
            )
        if net not in ("alex", "vgg", "squeeze"):
            raise ValueError(f"Unknown LPIPS net type: {net}. Use 'alex', 'vgg', or 'squeeze'.")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net
        # Initialize LPIPS model
        # normalize=True means inputs should be in [-1, 1] range
        self.loss_fn = lpips_lib.LPIPS(net=net).to(self.device)
        self.loss_fn.eval()

    def compute(
        self,
        images_pred: torch.Tensor,
        images_gt: torch.Tensor,
    ) -> torch.Tensor:
        """Compute LPIPS perceptual similarity.

        Args:
            images_pred: Predicted images, shape [B, H, W, 3] or [B, 3, H, W].
                Values should be in [0, 1] range.
            images_gt: Ground truth images, same shape as pred.
                Values should be in [0, 1] range.

        Returns:
            Scalar LPIPS distance (lower is better). Shape: [] (scalar tensor).
        """
        if images_pred.shape != images_gt.shape:
            raise ValueError(
                f"Shape mismatch: pred {images_pred.shape} vs gt {images_gt.shape}"
            )

        # LPIPS expects inputs in [-1, 1] range with channel-first layout [B, 3, H, W]
        images_pred = images_pred.to(self.device)
        images_gt = images_gt.to(self.device)

        # Convert from [0, 1] to [-1, 1]
        images_pred = images_pred * 2.0 - 1.0
        images_gt = images_gt * 2.0 - 1.0

        # Ensure channel-first layout for LPIPS
        if images_pred.dim() == 4 and images_pred.shape[-1] == 3:
            # [B, H, W, 3] -> [B, 3, H, W]
            images_pred = images_pred.permute(0, 3, 1, 2)
            images_gt = images_gt.permute(0, 3, 1, 2)

        with torch.no_grad():
            loss = self.loss_fn(images_pred, images_gt)

        # loss is [B, 1, 1, 1] or similar, return mean or single scalar
        return loss.mean()

    def __call__(
        self,
        images_pred: torch.Tensor,
        images_gt: torch.Tensor,
    ) -> torch.Tensor:
        """Allow call-style use in older evaluation code paths."""
        return self.compute(images_pred, images_gt)


def psnr_metric(
    images_pred: torch.Tensor,
    images_gt: torch.Tensor,
    max_val: float = 1.0,
) -> torch.Tensor:
    """Compute Peak Signal-to-Noise Ratio (PSNR) between predicted and ground truth images.

    PSNR is a pixel-level metric measured in decibels (dB). Higher values indicate
    better quality, with ~30-40 dB being typical for good quality reconstructions.

    Args:
        images_pred: Predicted images, shape [B, H, W, 3] or [H, W, 3].
            Values should be in [0, 1] or [0, max_val] range.
        images_gt: Ground truth images, same shape as pred.
        max_val: Maximum possible pixel value. Default: 1.0 for [0, 1] normalized images.

    Returns:
        Scalar PSNR value (higher is better). Shape: [] (scalar tensor).

    Example:
        >>> psnr = psnr_metric(rendered, ground_truth)  # both in [0, 1]
        >>> psnr = psnr_metric(rendered, ground_truth, max_val=255.0)  # for uint8
    """
    if isinstance(images_pred, torch.Tensor):
        images_pred = images_pred.detach().float()
    if isinstance(images_gt, torch.Tensor):
        images_gt = images_gt.detach().float()

    if images_pred.shape != images_gt.shape:
        raise ValueError(
            f"Shape mismatch: pred {images_pred.shape} vs gt {images_gt.shape}"
        )

    # Handle channel-first vs channel-last layouts
    if images_pred.dim() == 4 and images_pred.shape[1] == 3:
        # Channel-first [B, 3, H, W] -> channel-last [B, H, W, 3]
        images_pred = images_pred.permute(0, 2, 3, 1)
        images_gt = images_gt.permute(0, 2, 3, 1)

    mse = torch.mean((images_pred - images_gt) ** 2, dim=(-3, -2, -1))
    # Add small epsilon to avoid log(0)
    psnr = 10.0 * torch.log10(max_val**2 / (mse + 1e-10))
    return psnr.mean()


def ssim_metric(
    images_pred: torch.Tensor,
    images_gt: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    bit_depth: int = 8,
) -> torch.Tensor:
    """Compute Structural Similarity Index (SSIM) between predicted and ground truth images.

    SSIM measures perceived quality based on structural information, luminance contrast,
    and texture. Values range from -1 to 1, where 1 indicates identical images.

    This function uses a PyTorch implementation by default, falling back to skimage if
    the torchmetrics version is not available.

    Args:
        images_pred: Predicted images, shape [B, H, W, 3] or [B, 3, H, W].
            Values should be in [0, 1] range.
        images_gt: Ground truth images, same shape as pred.
        data_range: The dynamic range of the images. Default: 1.0 for [0, 1] images.
        window_size: Size of the Gaussian window for SSIM computation. Default: 11.
        bit_depth: Bit depth of the images (used for skimage fallback). Default: 8.

    Returns:
        Scalar SSIM value (higher is better). Shape: [] (scalar tensor).

    Example:
        >>> ssim = ssim_metric(rendered, ground_truth)
    """
    if isinstance(images_pred, torch.Tensor):
        images_pred = images_pred.detach().float()
    if isinstance(images_gt, torch.Tensor):
        images_gt = images_gt.detach().float()

    if images_pred.shape != images_gt.shape:
        raise ValueError(
            f"Shape mismatch: pred {images_pred.shape} vs gt {images_gt.shape}"
        )

    # Detect layout: [B, H, W, 3] or [B, 3, H, W]
    if images_pred.dim() == 4 and images_pred.shape[-1] == 3:
        # Channel-last [B, H, W, 3]
        layout = "channel_last"
    elif images_pred.dim() == 4 and images_pred.shape[1] == 3:
        # Channel-first [B, 3, H, W]
        layout = "channel_first"
    else:
        raise ValueError(
            f"Expected 4D tensor with 3 channels, got shape {images_pred.shape}"
        )

    device = images_pred.device

    # PyTorch-based SSIM implementation (handles batches and 3 channels)
    if layout == "channel_last":
        images_pred = images_pred.permute(0, 3, 1, 2)  # [B, 3, H, W]
        images_gt = images_gt.permute(0, 3, 1, 2)

    # Create Gaussian window
    channel = 3
    sigma = 1.5
    gauss = torch.tensor(
        [
            torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)))
            for x in range(window_size)
        ],
        device=device,
    )
    window = gauss / gauss.sum()
    window = window.view(1, 1, window_size, 1) * window.view(1, 1, 1, window_size)
    window = window.expand(channel, 1, window_size, window_size).contiguous()

    channels = channel
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    mu1 = F.conv2d(images_pred, window, padding=window_size // 2, groups=channels)
    mu2 = F.conv2d(images_gt, window, padding=window_size // 2, groups=channels)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(images_pred ** 2, window, padding=window_size // 2, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(images_gt ** 2, window, padding=window_size // 2, groups=channels) - mu2_sq
    sigma12 = F.conv2d(images_pred * images_gt, window, padding=window_size // 2, groups=channels) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    # Handle edge case where variance is very small
    ssim_map = torch.where(torch.isnan(ssim_map), torch.ones_like(ssim_map), ssim_map)

    return ssim_map.mean()


def compute_image_metrics(
    images_pred: Union[torch.Tensor, list],
    images_gt: Union[torch.Tensor, list],
    lpips_net: str = "alex",
    lpips_device: Optional[str] = None,
) -> dict:
    """Compute all image quality metrics (PSNR, SSIM, LPIPS) at once.

    This is a convenience function that computes all three metrics together.
    It handles list-of-tensors or batched tensors.

    Args:
        images_pred: Predicted/rendered images. Can be:
            - torch.Tensor of shape [B, H, W, 3] or [B, 3, H, W]
            - list of torch.Tensor, each of shape [H, W, 3] or [3, H, W]
            Values in [0, 1] range.
        images_gt: Ground truth images, same type and shape convention as pred.
        lpips_net: LPIPS network type ('alex', 'vgg', 'squeeze'). Default: 'alex'.

    Returns:
        Dictionary with keys:
            - 'psnr': float, Peak Signal-to-Noise Ratio in dB (higher is better)
            - 'ssim': float, Structural Similarity Index (0-1, higher is better)
            - 'lpips': float, LPIPS distance (lower is better)

    Example:
        >>> metrics = compute_image_metrics(rendered_images, gt_images)
        >>> print(f"PSNR: {metrics['psnr']:.2f}, SSIM: {metrics['ssim']:.4f}, LPIPS: {metrics['lpips']:.4f}")
    """
    # Convert lists to batched tensors if needed
    if isinstance(images_pred, list):
        images_pred = torch.stack([img.detach().float() if isinstance(img, torch.Tensor) else torch.tensor(img) for img in images_pred])
    if isinstance(images_gt, list):
        images_gt = torch.stack([img.detach().float() if isinstance(img, torch.Tensor) else torch.tensor(img) for img in images_gt])

    # Clamp to [0, 1] range
    images_pred = torch.clamp(images_pred, 0.0, 1.0)
    images_gt = torch.clamp(images_gt, 0.0, 1.0)

    # Compute metrics
    psnr = psnr_metric(images_pred, images_gt, max_val=1.0)
    ssim = ssim_metric(images_pred, images_gt, data_range=1.0)
    lpips_metric = LPIPSMetric(net=lpips_net, device=lpips_device)
    lpips = lpips_metric.compute(images_pred, images_gt)

    return {
        "psnr": psnr.item() if isinstance(psnr, torch.Tensor) else float(psnr),
        "ssim": ssim.item() if isinstance(ssim, torch.Tensor) else float(ssim),
        "lpips": lpips.item() if isinstance(lpips, torch.Tensor) else float(lpips),
    }
