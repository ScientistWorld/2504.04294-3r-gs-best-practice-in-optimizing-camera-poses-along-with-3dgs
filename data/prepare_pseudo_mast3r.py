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
from PIL import Image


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


def write_ascii_pointcloud_ply(output_path: Path, points_xyz: np.ndarray, points_rgb: np.ndarray) -> None:
    with open(output_path, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points_xyz)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for xyz, rgb in zip(points_xyz, points_rgb):
            f.write(
                f"{float(xyz[0]):.8f} {float(xyz[1]):.8f} {float(xyz[2]):.8f} "
                f"{int(rgb[0])} {int(rgb[1])} {int(rgb[2])}\n"
            )


def make_official_corr_index(x: float, y: float, factor_intr: float) -> int:
    x_512 = int(np.clip(np.floor(x * factor_intr), 0, 511))
    y_512 = int(np.clip(np.floor(y * factor_intr), 0, 511))
    return y_512 * 512 + x_512


def export_official_bundle(
    output_dir: Path,
    scene_dir: Path,
    img_names: list[str],
    K_dict: dict[str, list[list[float]]],
    extrinsics: dict[str, list[list[float]]],
    gt_camtoworlds: np.ndarray,
    world_points: list[dict[str, list[float]]],
    matches: dict[tuple[int, int], list[list[float]]],
    test_every: int,
) -> dict[str, int]:
    mast3r_dir = output_dir / "mast3r"
    mast3r_dir.mkdir(parents=True, exist_ok=True)

    train_global_indices = []
    test_global_indices = []
    train_stems = []
    test_stems = []
    for idx, name in enumerate(img_names):
        stem = Path(name).stem
        if test_every > 0 and idx % test_every == 0:
            test_global_indices.append(idx)
            test_stems.append(stem)
        else:
            train_global_indices.append(idx)
            train_stems.append(stem)

    with open(output_dir / "images_train.txt", "w") as f:
        for stem in train_stems:
            f.write(f"{stem}\n")
    with open(output_dir / "images_test.txt", "w") as f:
        for stem in test_stems:
            f.write(f"{stem}\n")

    image_path = output_dir / "images" / img_names[0]
    with Image.open(image_path) as im:
        width, _ = im.size
    factor_intr = 512.0 / float(width)

    train_name_to_local = {img_names[idx]: local_idx for local_idx, idx in enumerate(train_global_indices)}
    train_intrinsics = np.stack(
        [np.asarray(K_dict[img_names[idx]], dtype=np.float32) * factor_intr for idx in train_global_indices],
        axis=0,
    )
    train_camtoworlds = np.stack(
        [np.linalg.inv(np.asarray(extrinsics[img_names[idx]], dtype=np.float64)).astype(np.float32) for idx in train_global_indices],
        axis=0,
    )
    pose_gt_train = gt_camtoworlds[train_global_indices].astype(np.float32)
    pose_gt_test = gt_camtoworlds[test_global_indices].astype(np.float32)

    train_pairs = []
    max_corr = 0
    for (global_i, global_j), corr_list in sorted(matches.items()):
        name_i = img_names[global_i]
        name_j = img_names[global_j]
        if name_i not in train_name_to_local or name_j not in train_name_to_local:
            continue
        local_i = train_name_to_local[name_i]
        local_j = train_name_to_local[name_j]
        train_pairs.append((local_i, local_j, corr_list))
        max_corr = max(max_corr, len(corr_list))

    if not train_pairs:
        raise ValueError("No train-image correspondence pairs remain after applying the split.")

    num_pairs = len(train_pairs)
    corr_i = np.zeros((num_pairs, max_corr), dtype=np.int64)
    corr_j = np.zeros((num_pairs, max_corr), dtype=np.int64)
    corr_mask = np.zeros((num_pairs, max_corr), dtype=np.float32)
    corr_weight = np.zeros((num_pairs, max_corr), dtype=np.float32)
    corr_batch_idx = np.zeros((num_pairs, max_corr), dtype=np.int64)
    ei = np.zeros((num_pairs,), dtype=np.int64)
    ej = np.zeros((num_pairs,), dtype=np.int64)

    for pair_idx, (local_i, local_j, corr_list) in enumerate(train_pairs):
        ei[pair_idx] = local_i
        ej[pair_idx] = local_j
        for corr_idx, (xi, yi, xj, yj, conf) in enumerate(corr_list):
            corr_i[pair_idx, corr_idx] = make_official_corr_index(xi, yi, factor_intr)
            corr_j[pair_idx, corr_idx] = make_official_corr_index(xj, yj, factor_intr)
            corr_mask[pair_idx, corr_idx] = 1.0
            corr_weight[pair_idx, corr_idx] = float(conf)

    depthmaps = np.zeros((len(train_global_indices), 512, 512), dtype=np.float32)
    points_xyz = np.asarray([point["xyz"] for point in world_points], dtype=np.float32)
    points_rgb = np.asarray([point["rgb"] for point in world_points], dtype=np.uint8)

    np.save(mast3r_dir / "camera_intrinsics.npy", train_intrinsics)
    np.save(mast3r_dir / "camera_poses.npy", train_camtoworlds)
    np.save(output_dir / "pose_gt_train.npy", pose_gt_train)
    np.save(output_dir / "pose_gt_test.npy", pose_gt_test)
    np.save(mast3r_dir / "corr_i.npy", corr_i)
    np.save(mast3r_dir / "corr_j.npy", corr_j)
    np.save(mast3r_dir / "corr_mask.npy", corr_mask)
    np.save(mast3r_dir / "corr_weight.npy", corr_weight)
    np.save(mast3r_dir / "corr_batch_idx.npy", corr_batch_idx)
    np.save(mast3r_dir / "ei.npy", ei)
    np.save(mast3r_dir / "ej.npy", ej)
    np.save(mast3r_dir / "depthmaps.npy", depthmaps)
    write_ascii_pointcloud_ply(mast3r_dir / "pointcloud.ply", points_xyz, points_rgb)

    sparse_link = output_dir / "sparse"
    source_sparse = scene_dir / "sparse"
    if sparse_link.is_symlink() or sparse_link.is_file():
        sparse_link.unlink()
    elif sparse_link.is_dir():
        raise ValueError(f"Refusing to overwrite existing directory at {sparse_link}")
    sparse_link.symlink_to(source_sparse)

    return {
        "num_train_images": len(train_global_indices),
        "num_test_images": len(test_global_indices),
        "num_train_pairs": num_pairs,
        "max_corr_per_pair": max_corr,
    }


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

    gt_viewmats = np.stack(gt_viewmats, axis=0)
    gt_camtoworlds = np.linalg.inv(gt_viewmats)
    np.save(output_dir / "pose_gt_viewmats.npy", gt_viewmats)
    np.save(output_dir / "pose_gt_camtoworlds.npy", gt_camtoworlds)

    image_link = output_dir / "images"
    if image_link.exists() or image_link.is_symlink():
        image_link.unlink()
    image_link.symlink_to(image_dir)

    official_stats = export_official_bundle(
        output_dir=output_dir,
        scene_dir=scene_dir,
        img_names=img_names,
        K_dict=K_dict,
        extrinsics=extrinsics,
        gt_camtoworlds=gt_camtoworlds,
        world_points=world_points,
        matches=matches,
        test_every=args.test_every,
    )

    metadata = {
        "source_scene": str(scene_dir),
        "factor": args.factor,
        "seed": args.seed,
        "rotation_noise_deg": args.rotation_noise_deg,
        "translation_noise_std": args.translation_noise_std,
        "test_every": args.test_every,
        "num_images": len(img_names),
        "num_edges": len(scene_graph["edges"]),
        "num_train_images": official_stats["num_train_images"],
        "num_test_images": official_stats["num_test_images"],
        "num_train_pairs": official_stats["num_train_pairs"],
        "max_corr_per_pair": official_stats["max_corr_per_pair"],
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
