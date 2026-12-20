#!/usr/bin/env python3
"""Build the visible train-slice answer key from the public downloads (pure Python).

Writes eval/test/assets/:
  heldout_images/<name>.JPG  the 13 visible held-out views (factor-4 release images)
  answer_key.json            reference (COLMAP) camera-to-world poses of
                             - the held-out views,
                             - the training cameras scored on this slice
                               (every training camera whose index in
                               images_train.txt is a multiple of 8),
                             plus the camera intrinsics and the training-image
                             order every submitted pose array must follow.

Only scripts/download.sh calls this, and only when the committed assets are
missing. The sources are the official 3R-GS release scene folder (pose_gt_*.npy,
images_*.txt) and the public Mip-NeRF360 scene folder (images_4/, cameras.bin).
"""

from __future__ import annotations

import argparse
import ast
import array
import json
import shutil
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5), 4: ("OPENCV", 8)}


def load_npy_poses(path: Path) -> list:
    """Minimal .npy reader for float32/float64 [N, 4, 4] arrays."""
    with path.open("rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError(f"not a .npy file: {path}")
        major = f.read(2)[0]
        hlen = struct.unpack("<H" if major == 1 else "<I", f.read(2 if major == 1 else 4))[0]
        header = ast.literal_eval(f.read(hlen).decode("latin1"))
        if header["fortran_order"]:
            raise ValueError("fortran-ordered arrays are not supported")
        typecode = {"<f8": "d", "<f4": "f"}[header["descr"]]
        shape = header["shape"]
        n = 1
        for s in shape:
            n *= s
        data = array.array(typecode)
        data.frombytes(f.read(n * data.itemsize))
    if len(shape) != 3 or shape[1:] != (4, 4):
        raise ValueError(f"expected [N,4,4], got {shape}")
    return [[[float(data[i * 16 + r * 4 + c]) for c in range(4)] for r in range(4)] for i in range(shape[0])]


def read_intrinsics(cameras_bin: Path) -> dict:
    cams = {}
    with cameras_bin.open("rb") as f:
        (num,) = struct.unpack("<Q", f.read(8))
        for _ in range(num):
            cam_id, model_id = struct.unpack("<ii", f.read(8))
            w, h = struct.unpack("<QQ", f.read(16))
            name, n = _MODELS[model_id]
            cams[cam_id] = (name, w, h, struct.unpack("<" + "d" * n, f.read(8 * n)))
    name, w, h, p = cams[min(cams)]
    if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[:4]
    return {"width": int(w), "height": int(h), "fx": fx, "fy": fy, "cx": cx, "cy": cy}


def stems(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official_scene", required=True, type=Path)
    ap.add_argument("--raw_scene", required=True, type=Path)
    ap.add_argument("--out", default=HERE / "assets", type=Path)
    args = ap.parse_args()

    factor = 4
    train = stems(args.official_scene / "images_train.txt")
    official_test = stems(args.official_scene / "images_test.txt")
    views = stems(HERE / "heldout_views.txt")
    gt_train = load_npy_poses(args.official_scene / "pose_gt_train.npy")
    gt_test = load_npy_poses(args.official_scene / "pose_gt_test.npy")
    if len(gt_train) != len(train) or len(gt_test) != len(official_test):
        raise ValueError("pose / split length mismatch in the official scene folder")

    scored = [i for i in range(len(train)) if i % 8 == 0]
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    (out / "heldout_images").mkdir(parents=True)
    heldout = []
    for v in views:
        j = official_test.index(v)
        src = args.raw_scene / f"images_{factor}" / f"{v}.JPG"
        shutil.copy2(src, out / "heldout_images" / src.name)
        heldout.append({"name": v, "image": f"heldout_images/{src.name}", "c2w": gt_test[j]})

    key = {
        "slice": "train",
        "image_factor": factor,
        "intrinsics_full_resolution": read_intrinsics(args.raw_scene / "sparse" / "0" / "cameras.bin"),
        "train_image_names": train,
        "scored_train_indices": scored,
        "scored_train_c2w": [gt_train[i] for i in scored],
        "heldout": heldout,
    }
    (out / "answer_key.json").write_text(json.dumps(key) + "\n")
    print(f"[eval/train] {len(heldout)} held-out views, {len(scored)} scored training cameras -> {out}")


if __name__ == "__main__":
    main()
