#!/usr/bin/env python3
"""Export optimized train poses from an official 3R-GS checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


class CameraOptModule(torch.nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.embeds = torch.nn.Embedding(n, 9)
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, camtoworlds: torch.Tensor, embed_ids: torch.Tensor) -> torch.Tensor:
        pose_deltas = self.embeds(embed_ids)
        batch_shape = camtoworlds.shape[:-2]
        dx, drot = pose_deltas[..., :3], pose_deltas[..., 3:]
        rot = rotation_6d_to_matrix(drot + self.identity.expand(*batch_shape, -1))
        transform = torch.eye(4, device=camtoworlds.device).repeat((*batch_shape, 1, 1))
        transform[..., :3, :3] = rot
        transform[..., :3, 3] = dx
        return torch.matmul(camtoworlds, transform)


class CameraOptModuleMLP(torch.nn.Module):
    def __init__(self, n: int, mlp_width: int, mlp_depth: int, cam_scale: float):
        super().__init__()
        self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))
        self.embeds = torch.nn.Embedding(n, mlp_width)
        layers = [torch.nn.Linear(mlp_width, mlp_width), torch.nn.ReLU(inplace=True)]
        for _ in range(mlp_depth - 1):
            layers.extend([torch.nn.Linear(mlp_width, mlp_width), torch.nn.ReLU(inplace=True)])
        layers.append(torch.nn.Linear(mlp_width, 9))
        self.mlp = torch.nn.Sequential(*layers)
        self.cam_scale = cam_scale

    def forward(self, camtoworlds: torch.Tensor, embed_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.embeds(embed_ids)
        pose_deltas = self.mlp(embeddings)
        batch_shape = camtoworlds.shape[:-2]
        dx, drot = pose_deltas[..., :3], pose_deltas[..., 3:]
        rot = rotation_6d_to_matrix(drot + self.identity.expand(*batch_shape, -1))
        transform = torch.eye(4, device=camtoworlds.device).repeat((*batch_shape, 1, 1))
        transform[..., :3, :3] = rot
        transform[..., :3, 3] = dx * self.cam_scale
        return torch.matmul(camtoworlds, transform)


def infer_pose_opt_type(checkpoint_path: Path) -> str:
    cfg_path = checkpoint_path.parent.parent / "cfg.yml"
    if cfg_path.exists():
        for line in cfg_path.read_text().splitlines():
            if line.startswith("pose_opt_type:"):
                pose_opt_type = line.split(":", 1)[1].strip()
                if pose_opt_type:
                    return pose_opt_type
    return "mlp"


def infer_mlp_depth(state_dict: dict[str, torch.Tensor]) -> int:
    linear_count = len(
        [key for key in state_dict.keys() if key.startswith("mlp.") and key.endswith(".weight")]
    )
    return max(1, linear_count - 1)


def compute_cam_scale(camtoworlds: np.ndarray) -> float:
    positions = camtoworlds[:, :3, 3]
    centered = positions - positions.mean(axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export official 3R-GS optimized train poses.")
    parser.add_argument("--scene_dir", required=True, type=str)
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output_path", required=True, type=str)
    parser.add_argument("--device", default="cpu", type=str)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    scene_dir = Path(args.scene_dir)
    output_path = Path(args.output_path)

    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    if "pose_adjust" not in checkpoint:
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain pose_adjust state.")

    initial_camtoworlds = np.load(scene_dir / "mast3r" / "camera_poses.npy").astype(np.float32)
    camtoworlds_t = torch.from_numpy(initial_camtoworlds).to(args.device)
    embed_ids = torch.arange(len(initial_camtoworlds), device=args.device)

    pose_state = checkpoint["pose_adjust"]
    pose_opt_type = infer_pose_opt_type(checkpoint_path)
    if pose_opt_type == "sfm":
        module = CameraOptModule(len(initial_camtoworlds))
    else:
        mlp_width = int(pose_state["embeds.weight"].shape[1])
        mlp_depth = infer_mlp_depth(pose_state)
        module = CameraOptModuleMLP(
            len(initial_camtoworlds),
            mlp_width=mlp_width,
            mlp_depth=mlp_depth,
            cam_scale=compute_cam_scale(initial_camtoworlds),
        )

    module.load_state_dict(pose_state)
    module.to(args.device)
    module.eval()

    with torch.no_grad():
        optimized = module(camtoworlds_t, embed_ids).cpu().numpy().astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, optimized)
    print(output_path)


if __name__ == "__main__":
    main()
