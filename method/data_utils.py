# data_utils.py
# Data loading and camera management for 3R-GS reproduction.
#
# Supports two camera input formats:
#   1. MASt3R-SfM output (camera_params.json) - primary format for 3R-GS
#   2. COLMAP sparse output (binary or text) - fallback (Mip-NeRF360 uses binary)
#
# gsplat conventions:
#   - viewmats: world-to-camera 4x4 matrices [N, 4, 4]
#   - Ks:       camera intrinsics 3x3 matrices [N, 3, 3]
#   - camtoworlds = inverse(viewmats)
#   - camera position from viewmat: campos = -R^T @ t  (where [R|t] is top 3 rows)

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# pycolmap for binary COLMAP format (Mip-NeRF360 uses binary)
try:
    import pycolmap
    _HAVE_PYCOLMAP = True
except ImportError:
    _HAVE_PYCOLMAP = False


def load_named_split_indices(
    scene_dir: str | Path,
    img_names: List[str],
) -> Optional[Tuple[List[int], List[int]]]:
    """Load official-style split files when they are available.

    The released 3R-GS code expects `images_train.txt` and `images_test.txt`.
    Prepared scenes generated from COLMAP can mirror that format so training
    and evaluation use the same held-out views.
    """
    scene_dir = Path(scene_dir)
    train_path = scene_dir / "images_train.txt"
    test_path = scene_dir / "images_test.txt"
    if not train_path.exists() or not test_path.exists():
        return None

    def _read_names(path: Path) -> List[str]:
        with open(path, "r") as f:
            return [line.strip() for line in f if line.strip()]

    name_to_idx = {name: idx for idx, name in enumerate(img_names)}
    stem_to_idx = {Path(name).stem: idx for idx, name in enumerate(img_names)}
    train_names = _read_names(train_path)
    test_names = _read_names(test_path)

    unknown = [
        name for name in train_names + test_names
        if name not in name_to_idx and name not in stem_to_idx
    ]
    if unknown:
        raise ValueError(
            f"Split files in {scene_dir} reference unknown images: {sorted(set(unknown))[:5]}"
        )

    train_indices = [name_to_idx.get(name, stem_to_idx[name]) for name in train_names]
    test_indices = [name_to_idx.get(name, stem_to_idx[name]) for name in test_names]
    if not train_indices:
        raise ValueError(f"{train_path} did not contain any training images.")
    if not test_indices:
        raise ValueError(f"{test_path} did not contain any test images.")

    overlap = set(train_indices).intersection(test_indices)
    if overlap:
        raise ValueError(f"Train/test split overlap detected in {scene_dir}: {sorted(overlap)[:5]}")

    return train_indices, test_indices


# =============================================================================
# MASt3R-SfM Camera Parameter Loading
# =============================================================================

def load_mast3r_camera_params(camera_params_path: str) -> Dict[str, Any]:
    """Load camera parameters from MASt3R-SfM output JSON.

    Expected camera_params.json structure:
        {
            "img_name": ["img1.jpg", "img2.jpg", ...],
            "camera_intrinsics": {
                "K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],  # per image or shared
                ...
            },
            "camera_extrinsics": {
                "w2c": [[R|t], [0,0,0,1]],  # world-to-camera 4x4
                ...
            },
            "world_points": [...],   # 3D points per image (optional)
            "scene_graph": {...},    # sparse graph edges (optional)
        }

    Returns:
        Dict with keys: img_names, Ks, w2c_mats, image_dir (derived from path)
    """
    with open(camera_params_path, "r") as f:
        cp = json.load(f)

    img_names = cp["img_name"]
    num_cams = len(img_names)

    # Determine image directory from the camera_params path
    camera_dir = Path(camera_params_path).parent
    image_dir = camera_dir / "images"
    if not image_dir.is_dir():
        # Fallback: images may be next to camera_params.json
        image_dir = camera_dir

    # --- Load intrinsics ---
    cam_intr = cp.get("camera_intrinsics", {})
    K_list = []
    for i in range(num_cams):
        key = str(i) if str(i) in cam_intr else img_names[i]
        K_mat = cam_intr.get(key, cam_intr.get(img_names[i], cam_intr.get("K", None)))
        if K_mat is None:
            raise ValueError(f"Missing intrinsic matrix for image {i} ('{img_names[i]}')")
        K_list.append(np.array(K_mat, dtype=np.float64))

    # --- Load extrinsics (w2c = world-to-camera) ---
    cam_extr = cp.get("camera_extrinsics", {})
    w2c_mats = []
    for i in range(num_cams):
        key = str(i) if str(i) in cam_extr else img_names[i]
        w2c = cam_extr.get(key, cam_extr.get(img_names[i], None))
        if w2c is None:
            raise ValueError(f"Missing extrinsics for image {i} ('{img_names[i]}')")
        w2c_mats.append(np.array(w2c, dtype=np.float64))

    # --- Determine image dimensions ---
    # Try to read first image to get dimensions; cache for others
    first_img_path = image_dir / img_names[0]
    if first_img_path.exists():
        with Image.open(first_img_path) as im:
            W, H = im.size
    else:
        # Fallback: use intrinsics to infer (assumes principal point at center)
        K0 = K_list[0]
        W = int(2.0 * K0[0, 2])
        H = int(2.0 * K0[1, 2])
        print(f"[load_mast3r_camera_params] Could not find image at {first_img_path}, "
              f"inferring size from K: {W}x{H}")

    # Verify all images have the same dimensions (MASt3R expects this)
    for name in img_names:
        path = image_dir / name
        if path.exists():
            with Image.open(path) as im:
                w, h = im.size
            if (w, h) != (W, H):
                raise ValueError(
                    f"Image {name} has size {w}x{h}, expected {W}x{H}. "
                    "All images must have the same dimensions in MASt3R output."
                )

    return {
        "img_names": img_names,
        "Ks": K_list,
        "w2c_mats": w2c_mats,
        "image_dir": str(image_dir),
        "width": W,
        "height": H,
        "num_cameras": num_cams,
    }


def mast3r_w2c_to_viewmat(w2c: np.ndarray) -> np.ndarray:
    """Convert MASt3R w2c matrix to gsplat viewmat format.

    gsplat expects viewmats as world-to-camera 4x4 matrices in the format:
        [[R_00, R_01, R_02, t_0],
         [R_10, R_11, R_12, t_1],
         [R_20, R_21, R_22, t_2],
         [0,    0,    0,    1   ]]

    MASt3R-SfM exports w2c in the same [R|t] row-major format, so the matrix
    is already compatible. This function validates and ensures the bottom row
    is [0, 0, 0, 1].

    Camera position (world coords) from viewmat:
        campos = -R^T @ t

    Args:
        w2c: World-to-camera matrix [4, 4]

    Returns:
        viewmat: Same matrix, validated [4, 4]
    """
    w2c = np.array(w2c, dtype=np.float64)
    assert w2c.shape == (4, 4), f"w2c must be 4x4, got shape {w2c.shape}"

    # Ensure bottom row is [0, 0, 0, 1]
    viewmat = w2c.copy()
    viewmat[3, :] = np.array([0.0, 0.0, 0.0, 1.0])

    return viewmat


def load_cameras_as_tensors(
    camera_params_path: str,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Load all cameras from MASt3R output and convert to gsplat-ready tensors.

    Args:
        camera_params_path: Path to camera_params.json from MASt3R-SfM.
        device: Torch device to put tensors on.

    Returns:
        Dict with keys:
            viewmats:   [N, 4, 4] world-to-camera matrices
            Ks:         [N, 3, 3] intrinsic matrices
            image_paths: List[str] absolute paths to images
            image_indices: List[int] image indices (0 to N-1)
            width: int
            height: int
            num_cameras: int
            img_names: List[str]
    """
    cp = load_mast3r_camera_params(camera_params_path)

    num_cams = cp["num_cameras"]
    image_dir = cp["image_dir"]
    img_names = cp["img_names"]

    # Build gsplat-ready viewmats and Ks
    viewmats_np = []
    Ks_np = []

    for i in range(num_cams):
        w2c = cp["w2c_mats"][i]
        viewmat = mast3r_w2c_to_viewmat(w2c)
        viewmats_np.append(viewmat.astype(np.float32))

        K = cp["Ks"][i].astype(np.float32)
        Ks_np.append(K)

    viewmats = torch.from_numpy(np.stack(viewmats_np, axis=0)).to(device)  # [N, 4, 4]
    Ks = torch.from_numpy(np.stack(Ks_np, axis=0)).to(device)  # [N, 3, 3]

    image_paths = [str(Path(image_dir) / name) for name in img_names]

    return {
        "viewmats": viewmats,
        "Ks": Ks,
        "image_paths": image_paths,
        "image_indices": list(range(num_cams)),
        "width": cp["width"],
        "height": cp["height"],
        "num_cameras": num_cams,
        "img_names": img_names,
    }


# =============================================================================
# MASt3R Correspondence / Scene Graph Loading
# =============================================================================

def load_matches(matches_path: str) -> Dict[Tuple[int, int], List[Tuple]]:
    """Load MASt3R pairwise correspondence matches.

    Expected matches.json structure:
        {
            "0 1": [[x1, y1, x2, y2, conf], ...],   # matches between img 0 and img 1
            "0 2": [[x1, y1, x2, y2, conf], ...],
            ...
        }

    Keys are space-separated image index strings ("i j"). Each value is a list
    of matches where each match is [x_i, y_i, x_j, y_j, confidence].

    Args:
        matches_path: Path to matches.json file.

    Returns:
        matches: Dict mapping (i, j) -> list of (x_i, y_i, x_j, y_j, conf)
    """
    if not os.path.exists(matches_path):
        raise FileNotFoundError(f"Matches file not found: {matches_path}")

    with open(matches_path, "r") as f:
        raw = json.load(f)

    matches = {}
    for key_str, raw_matches in raw.items():
        parts = key_str.strip().split()
        if len(parts) != 2:
            raise ValueError(f"Invalid match key '{key_str}', expected 'i j'")
        i, j = int(parts[0]), int(parts[1])
        matches[(i, j)] = [
            (float(m[0]), float(m[1]), float(m[2]), float(m[3]), float(m[4]))
            for m in raw_matches
        ]

    return matches


def load_scene_graph(scene_graph_path: str) -> List[Tuple[int, int]]:
    """Load the sparse scene graph from MASt3R output.

    The scene graph encodes which image pairs have overlapping views and should
    have epipolar constraints applied. This is used in 3R-GS for selecting which
    image pairs to use for the epipolar distance loss.

    Expected scene_graph.json structure:
        {
            "edges": [[i, j], [i, k], ...],  # list of image index pairs
            ...  (other fields may be present)
        }

    Args:
        scene_graph_path: Path to scene_graph.json file.

    Returns:
        edges: List of (img_idx_i, img_idx_j) tuples.
    """
    if not os.path.exists(scene_graph_path):
        raise FileNotFoundError(f"Scene graph file not found: {scene_graph_path}")

    with open(scene_graph_path, "r") as f:
        sg = json.load(f)

    edges_raw = sg.get("edges", sg.get("graph", []))
    edges = []
    for e in edges_raw:
        if isinstance(e, (list, tuple)) and len(e) == 2:
            edges.append((int(e[0]), int(e[1])))
        else:
            raise ValueError(f"Invalid edge format: {e}")

    return edges


def build_correspondence_graph(
    matches_path: str,
    scene_graph_path: Optional[str] = None,
    min_confidence: float = 0.0,
) -> Dict[str, Any]:
    """Build the correspondence graph from MASt3R matches and scene graph.

    This combines the scene graph (which image pairs to consider) with the
    actual matches (2D-2D correspondences between overlapping images) to produce
    the data needed for the epipolar distance loss in 3R-GS.

    Args:
        matches_path: Path to matches.json.
        scene_graph_path: Optional path to scene_graph.json. If not provided,
            all pairs in matches.json are used.
        min_confidence: Minimum confidence threshold for matches. Matches with
            confidence < min_confidence are filtered out.

    Returns:
        Dict with keys:
            edges: List of (i, j) image index pairs
            matches: Dict {(i, j): [(x_i, y_i, x_j, y_j, conf), ...]}
            num_matches_per_edge: Dict {(i, j): int}
    """
    matches = load_matches(matches_path)

    if scene_graph_path is not None:
        edges = load_scene_graph(scene_graph_path)
    else:
        # Use all pairs that have matches
        edges = list(matches.keys())

    # Filter by confidence
    filtered_matches = {}
    for pair, match_list in matches.items():
        filtered = [
            (xi, yi, xj, yj, conf)
            for (xi, yi, xj, yj, conf) in match_list
            if conf >= min_confidence
        ]
        if filtered:
            filtered_matches[pair] = filtered

    # Filter edges to those that still have matches after confidence filtering
    valid_edges = [e for e in edges if e in filtered_matches]

    return {
        "edges": valid_edges,
        "matches": filtered_matches,
        "num_matches_per_edge": {e: len(filtered_matches.get(e, [])) for e in edges},
    }


# =============================================================================
# COLMAP Fallback Loader
# =============================================================================

def _quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    q = q / np.linalg.norm(q)
    R = np.array([
        [1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)],
    ], dtype=np.float64)
    return R


def _build_K_from_params(model: str, params: List[float], width: int, height: int, factor: int) -> np.ndarray:
    """Build 3x3 intrinsic matrix from COLMAP camera params.

    When factor > 1 and images were pre-downsampled, the COLMAP sparse
    still stores full-resolution dimensions. We divide by factor to get
    the intrinsics for the downsampled images.
    """
    if model in ("PINHOLE", "SIMPLE_PINHOLE"):
        if model == "SIMPLE_PINHOLE":
            fx = params[0] / factor
            fy = params[0] / factor
            cx = params[1] / factor
            cy = params[2] / factor
        else:  # PINHOLE
            fx = params[0] / factor
            fy = params[1] / factor
            cx = params[2] / factor
            cy = params[3] / factor
    elif model in ("SIMPLE_RADIAL", "RADIAL"):
        # Simple radial has params: [fx, cx, cy, k]
        fx = params[0] / factor
        fy = params[0] / factor
        cx = params[1] / factor
        cy = params[2] / factor
    else:
        # Fallback for other models (e.g., OPENCV, FULL_OPENCV)
        fx = params[0] / factor if len(params) > 0 else 500
        fy = params[0] / factor if len(params) > 0 else 500
        cx = (width // factor) / 2
        cy = (height // factor) / 2
        print(f"[load_colmap_cameras] Warning: camera model '{model}' may have "
              f"distortion. Using simplified pinhole K.")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def load_colmap_cameras(
    sparse_dir: str,
    image_dir: Optional[str] = None,
    factor: int = 1,
) -> Dict[str, Any]:
    """Load cameras from COLMAP sparse reconstruction output.

    Supports both binary (pycolmap) and text (images.txt) formats.
    Binary format is preferred (Mip-NeRF360 uses binary COLMAP).

    Args:
        sparse_dir: Path to COLMAP sparse directory.
            Binary format: sparse_dir/sparse/cameras.bin, images.bin
            Text format: sparse_dir/images.txt, cameras.txt
        image_dir: Optional path to images directory.
            If None, defaults to sparse_dir/images.
        factor: Downsample factor for intrinsics.

    Returns:
        Dict with keys: image_names, image_paths, camtoworlds [N,4,4],
            Ks [N,3,3], widths, heights, camera_ids, points, points_rgb, num_cameras.
    """
    if image_dir is None:
        image_dir = os.path.join(sparse_dir, "images")

    # Try pycolmap binary format first
    # Mip-NeRF360 structure: sparse_dir = ".../sparse/0" contains cameras.bin, images.bin, points3D.bin
    if _HAVE_PYCOLMAP:
        if os.path.exists(os.path.join(sparse_dir, "cameras.bin")):
            try:
                return _load_colmap_binary(sparse_dir, image_dir, factor)
            except Exception as e:
                print(f"[load_colmap_cameras] pycolmap failed ({e}), trying text format...")
        elif os.path.exists(os.path.join(sparse_dir, "images.txt")):
            return _load_colmap_text(sparse_dir, image_dir, factor)
        else:
            raise FileNotFoundError(
                f"No COLMAP data found in {sparse_dir}: "
                f"neither binary (.bin files) nor text format detected."
            )

    # Fall back to text format
    return _load_colmap_text(sparse_dir, image_dir, factor)


def _load_colmap_binary(sparse_dir: str, image_dir: str, factor: int) -> Dict[str, Any]:
    """Load COLMAP cameras from binary format using pycolmap 4.0+ API."""
    print(f"[load_colmap_cameras] Loading binary COLMAP from: {sparse_dir}")

    # pycolmap 4.0+ uses Reconstruction class instead of SceneManager
    recon = pycolmap.Reconstruction(sparse_dir)

    # Load cameras (intrinsics)
    cameras = recon.cameras  # dict: camera_id -> Camera
    print(f"[load_colmap_cameras] Found {len(cameras)} cameras.")

    # Load images (poses)
    images = recon.images  # dict: image_id -> Image
    print(f"[load_colmap_cameras] Found {len(images)} images.")

    image_names = []
    camtoworlds = []
    widths = []
    heights = []
    Ks = []
    camera_ids = []

    for img_id in sorted(images.keys()):
        img = images[img_id]
        cam = cameras[img.camera_id]

        # Image name
        image_names.append(img.name)

        # Camera-to-world pose: img.cam_from_world() returns Rigid3d
        # Rigid3d.matrix() gives 3x4 matrix; pad to 4x4
        c2w_34 = img.cam_from_world().inverse().matrix().astype(np.float32)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :] = c2w_34
        camtoworlds.append(c2w)

        # Image dimensions (downsampled)
        width = cam.width // factor
        height = cam.height // factor
        widths.append(width)
        heights.append(height)
        camera_ids.append(img.camera_id)

        # Build K from camera model
        # pycolmap 4.0+: CameraModelId is an enum, get name via .name property
        model_id = int(cam.model)
        model_name = pycolmap.CameraModelId(model_id).name
        params = list(cam.params)
        K = _build_K_from_params(model_name, params, cam.width, cam.height, factor)
        Ks.append(K)

    # Sort by image name
    order = np.argsort(image_names)
    image_names = [image_names[i] for i in order]
    camtoworlds = np.stack([camtoworlds[i] for i in order], axis=0)
    widths = [widths[i] for i in order]
    heights = [heights[i] for i in order]
    camera_ids = [camera_ids[i] for i in order]
    Ks = np.stack([Ks[i] for i in order], axis=0)

    image_paths = [os.path.join(image_dir, name) for name in image_names]

    points = None
    points_rgb = None
    if getattr(recon, "points3D", None):
        pts = []
        rgbs = []
        for point in recon.points3D.values():
            pts.append(point.xyz)
            rgbs.append(point.color)
        if pts:
            points = np.asarray(pts, dtype=np.float32)
            points_rgb = np.asarray(rgbs, dtype=np.uint8)
            print(f"[load_colmap_cameras] Loaded {len(points)} binary 3D points.")

    print(f"[load_colmap_cameras] Loaded {len(image_names)} images from binary COLMAP.")

    return {
        "image_names": image_names,
        "image_paths": image_paths,
        "camtoworlds": camtoworlds,
        "Ks": Ks,
        "widths": widths,
        "heights": heights,
        "camera_ids": camera_ids,
        "points": points,
        "points_rgb": points_rgb,
        "num_cameras": len(image_names),
    }


def _load_colmap_text(sparse_dir: str, image_dir: str, factor: int) -> Dict[str, Any]:
    """Load COLMAP cameras from text format (images.txt / cameras.txt)."""
    print(f"[load_colmap_cameras] Loading text COLMAP from: {sparse_dir}")
    images_txt = os.path.join(sparse_dir, "images.txt")
    cameras_txt = os.path.join(sparse_dir, "cameras.txt")
    points_txt = os.path.join(sparse_dir, "points3D.txt")

    if not os.path.exists(images_txt):
        raise FileNotFoundError(f"COLMAP images.txt not found: {images_txt}")

    # Parse cameras.txt
    cameras_data = {}
    if os.path.exists(cameras_txt):
        with open(cameras_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cam_id = int(parts[0])
                    model = parts[1]
                    w = int(parts[2])
                    h = int(parts[3])
                    params = [float(p) for p in parts[4:]]
                    cameras_data[cam_id] = {"model": model, "width": w, "height": h, "params": params}
                except (ValueError, IndexError):
                    continue

    # Parse images.txt
    image_names = []
    camtoworlds = []
    camera_ids = []
    widths = []
    heights = []

    with open(images_txt, "r") as f:
        content = f.read()

    blocks = re.split(r"\n(?=\d+\s+\d)", content)
    for block in blocks:
        lines = block.strip().split("\n")
        if not lines:
            continue
        header = lines[0].strip()
        if not header or header.startswith("#"):
            continue
        parts = header.split()
        if len(parts) < 10:
            continue
        try:
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            cam_id = int(parts[8])
            name = parts[9]
        except (ValueError, IndexError):
            continue

        # Quaternion to rotation matrix
        R = _quaternion_to_rotation_matrix(np.array([qw, qx, qy, qz]))
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R
        w2c[:3, 3] = [tx, ty, tz]
        c2w = np.linalg.inv(w2c).astype(np.float32)
        camtoworlds.append(c2w)
        image_names.append(name)
        camera_ids.append(cam_id)

        # Get dimensions
        if cam_id in cameras_data:
            cam = cameras_data[cam_id]
            widths.append(cam["width"] // factor)
            heights.append(cam["height"] // factor)
        else:
            img_path = os.path.join(image_dir, name)
            if os.path.exists(img_path):
                with Image.open(img_path) as im:
                    w_img, h_img = im.size
                widths.append(w_img // factor)
                heights.append(h_img // factor)
            else:
                raise ValueError(f"Cannot determine dimensions for camera {cam_id}, "
                                 f"image {name} not found at {img_path}")

    if not image_names:
        raise ValueError("No valid images found in COLMAP images.txt")

    # Sort by image name
    order = np.argsort(image_names)
    image_names = [image_names[i] for i in order]
    camtoworlds = np.stack([camtoworlds[i] for i in order], axis=0)
    camera_ids = [camera_ids[i] for i in order]
    widths = [widths[i] for i in order]
    heights = [heights[i] for i in order]

    # Build K matrices
    Ks = []
    for cam_id in camera_ids:
        if cam_id not in cameras_data:
            raise ValueError(f"Camera {cam_id} not found in cameras.txt")
        cam = cameras_data[cam_id]
        K = _build_K_from_params(cam["model"], cam["params"], cam["width"], cam["height"], factor)
        Ks.append(K)
    Ks = np.stack(Ks, axis=0)

    # Load 3D points
    points = None
    points_rgb = None
    if os.path.exists(points_txt):
        points_list = []
        rgb_list = []
        with open(points_txt, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 7:
                    continue
                try:
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
                    points_list.append([x, y, z])
                    rgb_list.append([r, g, b])
                except (ValueError, IndexError):
                    continue
        if points_list:
            points = np.array(points_list, dtype=np.float32)
            points_rgb = np.array(rgb_list, dtype=np.uint8)
            print(f"[load_colmap_cameras] Loaded {len(points)} 3D points.")

    image_paths = [os.path.join(image_dir, name) for name in image_names]

    return {
        "image_names": image_names,
        "image_paths": image_paths,
        "camtoworlds": camtoworlds,
        "Ks": Ks,
        "widths": widths,
        "heights": heights,
        "camera_ids": camera_ids,
        "points": points,
        "points_rgb": points_rgb,
        "num_cameras": len(image_names),
    }


# =============================================================================
# SceneDataset - Main Dataset Class
# =============================================================================

class SceneDataset(torch.utils.data.Dataset):
    """Dataset for 3R-GS that wraps MASt3R or COLMAP camera data.

    This dataset handles:
      - Loading camera parameters (MASt3R or COLMAP format)
      - Train/test split (configurable by image index ranges)
      - Per-image loading with torch tensors
      - Optionally loading correspondence data for epipolar loss

    gsplat output format:
      - viewmats: [N, 4, 4] world-to-camera (directly usable by gsplat rasterization)
      - Ks:       [N, 3, 3] camera intrinsics
      - image paths / indices for loading actual images

    Usage:
        # MASt3R format
        dataset = SceneDataset(
            scene_dir="/path/to/scene",
            data_format="mast3r",
            train_split=(0, 0.8),   # first 80% for training
        )

        # COLMAP format (fallback)
        dataset = SceneDataset(
            scene_dir="/path/to/scene",
            data_format="colmap",
            train_split=(0, 0.8),
        )

        # With correspondence data
        dataset = SceneDataset(
            scene_dir="/path/to/scene",
            data_format="mast3r",
            matches_path="/path/to/matches.json",
            scene_graph_path="/path/to/scene_graph.json",
        )

        sample = dataset[0]
        # sample keys: viewmat, K, image, image_idx, width, height
        # (plus correspondence keys if load_correspondences=True)
    """

    def __init__(
        self,
        scene_dir: str,
        data_format: str = "mast3r",
        train_split: Tuple[int, int] = (0, 0.8),
        test_every: Optional[int] = None,
        load_correspondences: bool = False,
        matches_path: Optional[str] = None,
        scene_graph_path: Optional[str] = None,
        min_confidence: float = 0.0,
        factor: int = 1,
        device: str = "cpu",
        transform=None,
    ):
        """
        Args:
            scene_dir: Path to scene directory.
            data_format: "mast3r" or "colmap".
            train_split: Tuple of (start_frac, end_frac) for training images,
                or (start_idx, end_idx) if test_every is provided.
                The remaining images are test images.
                Example: (0, 0.8) means first 80% train, rest test.
                         (0, 100) means first 100 images train if test_every not set.
            test_every: If set, sample every test_every-th image for test set.
                When set, train_split is interpreted as (start_idx, end_idx)
                and test images are taken from those indices by test_every stride.
                When None, train_split is (start_frac, end_frac) of all images.
            load_correspondences: If True, loads correspondence graph data.
            matches_path: Path to matches.json. Required if load_correspondences=True.
            scene_graph_path: Path to scene_graph.json. Optional.
            min_confidence: Minimum confidence for filtering matches.
            factor: Downsample factor for COLMAP images.
            device: Torch device for tensors.
            transform: Optional transform to apply to images.
        """
        self.scene_dir = scene_dir
        self.data_format = data_format.lower()
        self.device = device
        self.transform = transform

        assert self.data_format in ("mast3r", "colmap"), \
            f"data_format must be 'mast3r' or 'colmap', got '{data_format}'"

        # --- Load cameras based on format ---
        if self.data_format == "mast3r":
            camera_params_path = os.path.join(scene_dir, "camera_params.json")
            cam_data = load_cameras_as_tensors(camera_params_path, device=device)

            self.viewmats = cam_data["viewmats"]        # [N, 4, 4]
            self.Ks = cam_data["Ks"]                    # [N, 3, 3]
            self.image_paths = cam_data["image_paths"]  # List[str]
            self.img_names = cam_data["img_names"]
            self.width = cam_data["width"]
            self.height = cam_data["height"]
            self.num_cameras = cam_data["num_cameras"]
            self.image_indices = list(range(self.num_cameras))

        else:  # colmap
            sparse_dir = os.path.join(scene_dir, "sparse", "0")
            if not os.path.exists(sparse_dir):
                sparse_dir = os.path.join(scene_dir, "sparse")
            # Auto-detect image directory based on factor
            if factor > 1:
                guessed_image_dir = os.path.join(scene_dir, f"images_{factor}")
                if os.path.exists(guessed_image_dir):
                    image_dir = guessed_image_dir
                else:
                    image_dir = os.path.join(scene_dir, "images")
            else:
                image_dir = os.path.join(scene_dir, "images")
            if not os.path.exists(image_dir):
                image_dir = None

            colmap_data = load_colmap_cameras(sparse_dir, image_dir=image_dir, factor=factor)

            self.cam_data_colmap = colmap_data
            self.viewmats = torch.from_numpy(colmap_data["camtoworlds"]).to(device)  # will convert to viewmat below
            self.viewmats = torch.linalg.inv(self.viewmats)  # COLMAP stores camtoworld, gsplat wants w2c (viewmat)
            self.Ks = torch.from_numpy(colmap_data["Ks"]).to(device)
            self.image_paths = colmap_data["image_paths"]
            self.img_names = colmap_data["image_names"]
            self.widths_list = colmap_data["widths"]
            self.heights_list = colmap_data["heights"]
            self.num_cameras = colmap_data["num_cameras"]
            self.points = colmap_data["points"]
            self.points_rgb = colmap_data["points_rgb"]
            self.image_indices = list(range(self.num_cameras))
            # For COLMAP, all images should have same dimensions
            self.width = self.widths_list[0]
            self.height = self.heights_list[0]

        # --- Train/test split ---
        N = self.num_cameras
        named_split = load_named_split_indices(scene_dir, self.img_names)
        if named_split is not None:
            self.train_indices, test_list = named_split
            self.test_indices = set(test_list)
        elif test_every is not None:
            # test_every mode: every test_every-th image is a test image
            all_indices = list(range(N))
            self.test_indices = set(all_indices[::test_every])
        else:
            # Fraction mode: train on [start_idx, end_idx), test on the remainder.
            start_frac, end_frac = train_split
            start_idx = int(start_frac * N)
            end_idx = int(end_frac * N)
            start_idx = max(0, start_idx)
            end_idx = min(N, end_idx)
            self.train_indices = list(range(start_idx, end_idx))
            self.test_indices = set(i for i in range(N) if i < start_idx or i >= end_idx)

        if named_split is None and test_every is not None:
            self.train_indices = [i for i in range(N) if i not in self.test_indices]
        self.all_indices = list(range(N))

        # Build mapping from dataset index to original image index
        # The dataset iterates over train images
        self._index_map = self.train_indices

        # --- Load correspondences if requested ---
        self.correspondences = None
        if load_correspondences:
            if matches_path is None:
                matches_path = os.path.join(scene_dir, "matches.json")
            if not os.path.exists(matches_path):
                raise FileNotFoundError(
                    f"Matches file not found at {matches_path}. "
                    "Set load_correspondences=False or provide a valid matches_path."
                )
            self.correspondences = build_correspondence_graph(
                matches_path=matches_path,
                scene_graph_path=scene_graph_path,
                min_confidence=min_confidence,
            )

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a single training sample.

        Returns:
            Dict with keys:
                viewmat:  [4, 4] world-to-camera matrix
                K:        [3, 3] intrinsic matrix
                image:    [H, W, 3] uint8 image as float32/255
                image_idx: int original image index
                width:    int
                height:   int
                image_path: str (absolute path)
                And optionally (if correspondences loaded):
                edges:       List[(i, j)] image index pairs in scene graph
                matches:      Dict {(i,j): [(x_i,y_i,x_j,y_j,conf), ...]}
        """
        orig_idx = self._index_map[idx]

        # Load image
        img_path = self.image_paths[orig_idx]
        with Image.open(img_path) as im:
            # Convert to RGB if needed (handles RGBA, grayscale, etc.)
            if im.mode != "RGB":
                im = im.convert("RGB")
            image = np.array(im, dtype=np.float32) / 255.0

        if self.transform is not None:
            image = self.transform(image)

        sample = {
            "viewmat": self.viewmats[orig_idx].float(),
            "K": self.Ks[orig_idx].float(),
            "image": torch.from_numpy(image).float(),
            "image_idx": orig_idx,
            "width": self.width,
            "height": self.height,
            "image_path": self.image_paths[orig_idx],
        }

        if self.correspondences is not None:
            sample["edges"] = self.correspondences["edges"]
            sample["matches"] = self.correspondences["matches"]

        return sample

    def get_test_item(self, idx: int) -> Dict[str, Any]:
        """Return a test sample by its position in the test set."""
        test_list = sorted(list(self.test_indices))
        orig_idx = test_list[idx]
        return self._get_item_by_orig_idx(orig_idx)

    def _get_item_by_orig_idx(self, orig_idx: int) -> Dict[str, Any]:
        """Return a sample by its original image index (not dataset index)."""
        with Image.open(self.image_paths[orig_idx]) as im:
            if im.mode != "RGB":
                im = im.convert("RGB")
            image = np.array(im, dtype=np.float32) / 255.0

        if self.transform is not None:
            image = self.transform(image)

        return {
            "viewmat": self.viewmats[orig_idx].float(),
            "K": self.Ks[orig_idx].float(),
            "image": torch.from_numpy(image).float(),
            "image_idx": orig_idx,
            "width": self.width,
            "height": self.height,
            "image_path": self.image_paths[orig_idx],
        }

    def get_batch(
        self,
        indices: List[int],
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Get a batch of samples as properly shaped tensors for gsplat.

        This method is convenient for training loops that need batched tensors
        for gsplat.rasterization().

        Args:
            indices: List of dataset indices (0 to len(dataset)-1).
            device: Optional device override.

        Returns:
            Dict with batched tensors:
                viewmats: [B, 4, 4]
                Ks:       [B, 3, 3]
                images:   [B, H, W, 3]
                image_idxs: [B]
                widths:   int
                heights:  int
        """
        if device is None:
            device = self.device

        batch_viewmats = []
        batch_Ks = []
        batch_images = []
        batch_idxs = []

        for idx in indices:
            sample = self[idx]
            batch_viewmats.append(sample["viewmat"])
            batch_Ks.append(sample["K"])
            batch_images.append(sample["image"])
            batch_idxs.append(sample["image_idx"])

        return {
            "viewmats": torch.stack(batch_viewmats, dim=0).to(device),
            "Ks": torch.stack(batch_Ks, dim=0).to(device),
            "images": torch.stack(batch_images, dim=0).to(device),
            "image_idxs": torch.tensor(batch_idxs, dtype=torch.long, device=device),
            "width": self.width,
            "height": self.height,
        }

    def get_all_cameras(self) -> Dict[str, torch.Tensor]:
        """Return all camera parameters as tensors (for the full scene).

        Useful for computing scene scale, scene center, or batched evaluation.

        Returns:
            Dict with viewmats [N,4,4], Ks [N,3,3], image_paths, image_indices.
        """
        return {
            "viewmats": self.viewmats,
            "Ks": self.Ks,
            "image_paths": self.image_paths,
            "image_indices": torch.tensor(self.image_indices, dtype=torch.long, device=self.device),
        }

    def get_scene_scale(self) -> float:
        """Compute scene scale (max distance from scene center to any camera).

        Used by gsplat to set appropriate Gaussian initialization scales.
        """
        # Camera positions from viewmats: campos = -R^T @ t
        viewmats_cpu = self.viewmats.cpu().numpy()
        positions = []
        for v in viewmats_cpu:
            R = v[:3, :3]
            t = v[:3, 3]
            campos = -R.T @ t
            positions.append(campos)
        positions = np.array(positions)
        center = positions.mean(axis=0)
        dists = np.linalg.norm(positions - center, axis=1)
        return float(dists.max())

    def get_camera_scale(self, train_only: bool = True) -> float:
        """Compute RMS camera spread for pose-delta translation scaling.

        The official 3R-GS release scales translation deltas by the RMS distance
        of training camera centers from their mean. Using the train split avoids
        leaking held-out views into the pose parameterization.
        """
        viewmats = self.viewmats
        if train_only:
            viewmats = viewmats[self.train_indices]

        viewmats_cpu = viewmats.detach().cpu().numpy()
        positions = []
        for v in viewmats_cpu:
            R = v[:3, :3]
            t = v[:3, 3]
            positions.append(-R.T @ t)
        positions = np.asarray(positions, dtype=np.float32)
        center = positions.mean(axis=0, keepdims=True)
        centered = positions - center
        return float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))

    def get_correspondences(self) -> Optional[Dict[str, Any]]:
        """Return correspondence data if loaded, else None."""
        return self.correspondences

    @property
    def num_train(self) -> int:
        return len(self.train_indices)

    @property
    def num_test(self) -> int:
        return len(self.test_indices)

    @property
    def train_image_indices(self) -> List[int]:
        return self.train_indices

    @property
    def test_image_indices(self) -> List[int]:
        return sorted(list(self.test_indices))
