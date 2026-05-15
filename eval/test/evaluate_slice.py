#!/usr/bin/env python3
"""Run the held-out test evaluation slice for a prepared 3R-GS scene."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
SLICE_TEST_FILE = Path(__file__).with_name("images_test.txt")


def _symlink_or_copy(src: Path, dst: Path) -> None:
    if src.name in {"images_train.txt", "images_test.txt"}:
        shutil.copy2(src, dst)
        return

    try:
        target = src.resolve() if src.is_symlink() else src
        os.symlink(target, dst, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)


def _read_stems(path: Path) -> list[str]:
    with path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def _write_sliced_test_poses(scene_dir: Path, tmp_dir: Path) -> None:
    """Keep official test-pose rows aligned after replacing images_test.txt."""
    full_test_list = scene_dir / "images_test.txt"
    full_test_poses = scene_dir / "pose_gt_test.npy"
    if not full_test_list.exists() or not full_test_poses.exists():
        return

    full_stems = _read_stems(full_test_list)
    slice_stems = _read_stems(SLICE_TEST_FILE)
    stem_to_idx = {stem: idx for idx, stem in enumerate(full_stems)}

    missing = [stem for stem in slice_stems if stem not in stem_to_idx]
    if missing:
        raise ValueError(
            "Test slice references images not present in the scene's official "
            f"test split: {missing[:5]}"
        )

    poses = np.load(full_test_poses)
    if len(poses) != len(full_stems):
        raise ValueError(
            f"pose_gt_test.npy has {len(poses)} poses but images_test.txt has "
            f"{len(full_stems)} entries in {scene_dir}."
        )

    sliced = poses[[stem_to_idx[stem] for stem in slice_stems]]
    np.save(tmp_dir / "pose_gt_test.npy", sliced)


def build_slice_scene(scene_dir: Path) -> Path:
    if not scene_dir.exists():
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")
    if not SLICE_TEST_FILE.exists():
        raise FileNotFoundError(f"Slice file not found: {SLICE_TEST_FILE}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="3rgs_eval_test_"))
    for child in scene_dir.iterdir():
        if child.name in {"images_test.txt", "pose_gt_test.npy"}:
            continue
        _symlink_or_copy(child, tmp_dir / child.name)
    _write_sliced_test_poses(scene_dir, tmp_dir)
    shutil.copy2(SLICE_TEST_FILE, tmp_dir / "images_test.txt")
    return tmp_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of a prepared 3R-GS scene.")
    parser.add_argument("--scene_dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--experiment_name", required=True)
    parser.add_argument("--method_name", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--pose_refine_steps", required=True, type=int)
    parser.add_argument("--pose_refine_lr", required=True, type=float)
    parser.add_argument("--pred_train_poses", default=None)
    args = parser.parse_args()

    slice_scene = build_slice_scene(Path(args.scene_dir))
    try:
        cmd = [
            sys.executable,
            "-m",
            "eval.run_scene_eval",
            "--scene_dir",
            str(slice_scene),
            "--checkpoint",
            args.checkpoint,
            "--experiment_name",
            args.experiment_name,
            "--method_name",
            args.method_name,
            "--output_json",
            args.output_json,
            "--pose_refine_steps",
            str(args.pose_refine_steps),
            "--pose_refine_lr",
            str(args.pose_refine_lr),
        ]
        if args.pred_train_poses:
            cmd.extend(["--pred_train_poses", args.pred_train_poses])

        subprocess.run(cmd, cwd=WORKSPACE_ROOT, check=True)
    finally:
        shutil.rmtree(slice_scene, ignore_errors=True)


if __name__ == "__main__":
    main()
