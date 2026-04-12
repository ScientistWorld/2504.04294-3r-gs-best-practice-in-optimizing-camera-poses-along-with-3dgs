#!/usr/bin/env python3
"""Prepare pseudo-MASt3R inputs from a COLMAP reconstruction.

This substitutes the unavailable MASt3R-SfM outputs with a deterministic export
constructed from COLMAP:
  - camera_params.json with perturbed world-to-camera poses
  - matches.json from COLMAP point tracks
  - scene_graph.json from image pairs with enough correspondences
  - ground-truth camera poses for pose evaluation

The paper method itself is unchanged: the trainer still consumes imperfect
camera poses plus pairwise correspondences and optimizes 3R-GS end to end.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pycolmap


def axis_angle_to_matrix(vec: np.ndarray) -> np.ndarray:
    theta = np.linalg.norm(vec)
    if theta < 1e-10:
        return np.eye(3, dtype=np.float64)
    axis = vec / theta
    x, y, z = axis
    K = np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ], dtype=np.float64)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def perturb_viewmat(w2c: np.ndarray, rng: np.random.Generator, rot_deg: float, trans_std: float) -> np.ndarray:
    rot_noise = np.deg2rad(rot_deg) * rng.normal(size=3)
    trans_noise = trans_std * rng.normal(size=3)
    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = axis_angle_to_matrix(rot_noise)
    delta[:3, 3] = trans_noise
    perturbed = w2c @ delta
    perturbed[3] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return perturbed


def build_matches(recon: pycolmap.Reconstruction, image_order: dict[int, int], factor: int, min_pair_matches: int):
    matches = defaultdict(list)

    for point in recon.points3D.values():
        track = list(point.track.elements)
        if len(track) < 2:
            continue

        observations = []
        for elem in track:
            image_id = elem.image_id
            if image_id not in recon.images:
                continue
            image = recon.images[image_id]
            point2d = image.points2D[elem.point2D_idx]
            xy = np.asarray(point2d.xy, dtype=np.float64) / float(factor)
            observations.append((image_order[image_id], xy))

        for (idx_i, xy_i), (idx_j, xy_j) in combinations(observations, 2):
            if idx_i == idx_j:
                continue
            key = (min(idx_i, idx_j), max(idx_i, idx_j))
            if idx_i < idx_j:
                xi, yi = xy_i.tolist()
                xj, yj = xy_j.tolist()
            else:
                xi, yi = xy_j.tolist()
                xj, yj = xy_i.tolist()
            conf = float(1.0 / (1.0 + max(point.error, 0.0)))
            matches[key].append([xi, yi, xj, yj, conf])

    filtered = {pair: corr for pair, corr in matches.items() if len(corr) >= min_pair_matches}
    scene_graph = {"edges": [[i, j] for (i, j) in sorted(filtered.keys())]}
    return filtered, scene_graph


def main():
    parser = argparse.ArgumentParser(description="Prepare pseudo-MASt3R inputs from COLMAP.")
    parser.add_argument("--scene_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--factor", default=4, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--rotation_noise_deg", default=3.0, type=float)
    parser.add_argument("--translation_noise_std", default=0.02, type=float)
    parser.add_argument("--min_pair_matches", default=24, type=int)
    parser.add_argument(
        "--test_every",
        default=8,
        type=int,
        help="Write official-style split files by holding out every N-th frame for test.",
    )
    args = parser.parse_args()

    scene_dir = Path(args.scene_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sparse_dir = scene_dir / "sparse" / "0"
    if not sparse_dir.exists():
        sparse_dir = scene_dir / "sparse"
    recon = pycolmap.Reconstruction(str(sparse_dir))

    image_dir = scene_dir / f"images_{args.factor}"
    if not image_dir.exists():
        image_dir = scene_dir / "images"
    if not image_dir.exists():
        raise FileNotFoundError(f"Could not locate images for {scene_dir}")

    images_sorted = sorted(recon.images.items(), key=lambda item: item[1].name)
    image_order = {image_id: idx for idx, (image_id, _) in enumerate(images_sorted)}

    rng = np.random.default_rng(args.seed)
    img_names = []
    K_dict = {}
    extrinsics = {}
    gt_viewmats = []

    for image_id, image in images_sorted:
        cam = recon.cameras[image.camera_id]
        img_names.append(image.name)

        c2w_34 = image.cam_from_world().inverse().matrix().astype(np.float64)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :] = c2w_34
        w2c = np.linalg.inv(c2w)
        gt_viewmats.append(w2c.astype(np.float32))

        params = list(cam.params)
        if len(params) >= 4:
            fx = params[0] / args.factor
            fy = params[1] / args.factor
            cx = params[2] / args.factor
            cy = params[3] / args.factor
        else:
            fx = fy = float(cam.width) / args.factor
            cx = float(cam.width) / (2 * args.factor)
            cy = float(cam.height) / (2 * args.factor)
        K_dict[image.name] = [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ]

        extrinsics[image.name] = perturb_viewmat(
            w2c=w2c,
            rng=rng,
            rot_deg=args.rotation_noise_deg,
            trans_std=args.translation_noise_std,
        ).tolist()

    matches, scene_graph = build_matches(
        recon=recon,
        image_order=image_order,
        factor=args.factor,
        min_pair_matches=args.min_pair_matches,
    )

    world_points = []
    for point in recon.points3D.values():
        rgb = point.color.tolist() if hasattr(point, "color") else [128, 128, 128]
        world_points.append({
            "xyz": np.asarray(point.xyz, dtype=np.float64).tolist(),
            "rgb": [int(c) for c in rgb],
        })

    camera_params = {
        "img_name": img_names,
        "camera_intrinsics": K_dict,
        "camera_extrinsics": extrinsics,
        "world_points": world_points,
    }

    with open(output_dir / "camera_params.json", "w") as f:
        json.dump(camera_params, f)
    with open(output_dir / "matches.json", "w") as f:
        json.dump({f"{i} {j}": corr for (i, j), corr in matches.items()}, f)
    with open(output_dir / "scene_graph.json", "w") as f:
        json.dump(scene_graph, f)

    train_names = []
    test_names = []
    for idx, name in enumerate(img_names):
        if args.test_every > 0 and idx % args.test_every == 0:
            test_names.append(name)
        else:
            train_names.append(name)

    with open(output_dir / "images_train.txt", "w") as f:
        for name in train_names:
            f.write(f"{name}\n")

    with open(output_dir / "images_test.txt", "w") as f:
        for name in test_names:
            f.write(f"{name}\n")

    gt_viewmats = np.stack(gt_viewmats, axis=0)
    gt_camtoworlds = np.linalg.inv(gt_viewmats)
    np.save(output_dir / "pose_gt_viewmats.npy", gt_viewmats)
    np.save(output_dir / "pose_gt_camtoworlds.npy", gt_camtoworlds)

    image_link = output_dir / "images"
    if image_link.exists() or image_link.is_symlink():
        image_link.unlink()
    image_link.symlink_to(image_dir)

    metadata = {
        "source_scene": str(scene_dir),
        "factor": args.factor,
        "seed": args.seed,
        "rotation_noise_deg": args.rotation_noise_deg,
        "translation_noise_std": args.translation_noise_std,
        "test_every": args.test_every,
        "num_images": len(img_names),
        "num_edges": len(scene_graph["edges"]),
        "num_train_images": len(train_names),
        "num_test_images": len(test_names),
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
