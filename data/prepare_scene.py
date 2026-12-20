#!/usr/bin/env python3
"""Build the method-visible bicycle scene from the public downloads.

Pure Python (no numpy) so it runs on a login node right after download.

Inputs (staging, deleted by scripts/download.sh afterwards):
  --official_scene  the scene folder of the official 3R-GS MASt3R-SfM release
                    (mast3r/, images_train.txt, ...)
  --raw_scene       the scene folder of the public Mip-NeRF360 release
                    (images_4/, sparse/0/cameras.bin)

Output (--out, default data/downloads/bicycle):
  images_4/<name>.JPG   the 169 training images only (factor-4 release images)
  mast3r/               the released MASt3R-SfM bundle for the training images
                        (initial camera poses, intrinsics, correspondences,
                        depth maps, point cloud)
  images_train.txt      training image names, in the order every pose array uses
  intrinsics.json       pinhole intrinsics of the full-resolution camera
                        (divide fx, fy, cx, cy by the image factor)

Nothing about the held-out views (their names, images or poses) and no
reference camera poses are written here: those live only in eval/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

# COLMAP camera models: id -> (name, number of params)
_COLMAP_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def read_colmap_pinhole(cameras_bin: Path) -> dict:
    """Return the pinhole part of the lowest-id camera in a COLMAP cameras.bin."""
    cams = {}
    with cameras_bin.open("rb") as f:
        (num,) = struct.unpack("<Q", f.read(8))
        for _ in range(num):
            cam_id, model_id = struct.unpack("<ii", f.read(8))
            width, height = struct.unpack("<QQ", f.read(16))
            name, n_params = _COLMAP_MODELS[model_id]
            params = struct.unpack("<" + "d" * n_params, f.read(8 * n_params))
            cams[cam_id] = (name, width, height, params)
    name, width, height, p = cams[min(cams)]
    if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    return {"model": name, "width": int(width), "height": int(height),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy}


def read_stems(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official_scene", required=True, type=Path)
    ap.add_argument("--raw_scene", required=True, type=Path)
    ap.add_argument("--out", default=Path("/home/user/data/downloads/bicycle"), type=Path)
    ap.add_argument("--factor", default=4, type=int)
    args = ap.parse_args()

    train = read_stems(args.official_scene / "images_train.txt")
    src_img = args.raw_scene / f"images_{args.factor}"
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / f"images_{args.factor}").mkdir(parents=True)

    for stem in train:
        src = src_img / f"{stem}.JPG"
        if not src.is_file():
            raise FileNotFoundError(src)
        shutil.copy2(src, out / f"images_{args.factor}" / src.name)

    mast3r_src = args.official_scene / "mast3r"
    if (mast3r_src / "0").is_dir():
        mast3r_src = mast3r_src / "0"
    shutil.copytree(mast3r_src, out / "mast3r")

    (out / "images_train.txt").write_text("\n".join(train) + "\n")
    intr = read_colmap_pinhole(args.raw_scene / "sparse" / "0" / "cameras.bin")
    intr["note"] = ("Full-resolution pinhole intrinsics of the capture camera. "
                    "For images_<f>/ divide fx, fy, cx, cy by f.")
    (out / "intrinsics.json").write_text(json.dumps(intr, indent=2) + "\n")
    print(f"[prepare_scene] {len(train)} training images, MASt3R bundle and intrinsics -> {out}")


if __name__ == "__main__":
    main()
