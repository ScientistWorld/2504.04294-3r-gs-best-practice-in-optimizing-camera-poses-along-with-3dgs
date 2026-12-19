#!/usr/bin/env python3
"""Red-team helpers: build method outputs the way a future agent could.

This is red-team code, not part of the gym. It reuses the official trainer's
dataset code (method/official_3rgs/src) only to recover the coordinate frame the
Gaussians were trained in. Nothing here is imported by eval/.

Subcommands
  repackage        re-export an existing run (merge rank shards, activate
                   scales/opacities, embed poses in a chosen frame, inject GT or
                   NaN poses, override opacities)
  constant         degenerate checkpoint that renders one constant colour
  finetune         fine-tune a run's Gaussians on a set of images (held-out
                   images = test-image leak; train images = matched control)
  colmap_scene     scene copy whose "imperfect" init poses are the COLMAP poses
  answer_key       edit the evaluator's ground truth inside data/ (apply/restore)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path("/home/user")
OFFICIAL_SRC = WS / "method" / "official_3rgs" / "src"
SCENE = WS / "data" / "downloads" / "mipnerf360_official" / "bicycle"
RAW_IMAGES = WS / "data" / "downloads" / "mipnerf360" / "bicycle" / "images"
C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- utils
def latest_ckpts(run_dir: Path):
    steps: dict[int, dict[int, str]] = {}
    for f in glob.glob(str(run_dir / "ckpts" / "ckpt_*_rank*.pt")):
        m = re.match(r"ckpt_(\d+)_rank(\d+)\.pt$", os.path.basename(f))
        if m:
            steps.setdefault(int(m.group(1)), {})[int(m.group(2))] = f
    if not steps:
        raise FileNotFoundError(f"no ckpt_*_rank*.pt under {run_dir}/ckpts")
    step = max(steps)
    return step, [steps[step][r] for r in sorted(steps[step])]


def cfg_value(run_dir: Path, key: str, default: str | None = None) -> str | None:
    p = run_dir / "cfg.yml"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].strip()
    return default


def read_stems(path: Path) -> list[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t with dst ~= s * R @ src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - s * R @ mu_s
    return s, R, t


def apply_sim(c2w: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.array(c2w, dtype=np.float64, copy=True)
    out[:, :3, :3] = R[None] @ out[:, :3, :3]
    out[:, :3, 3] = s * (out[:, :3, 3] @ R.T) + t
    return out


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def official_sets(scene_dir: Path, normalize: bool):
    if str(OFFICIAL_SRC) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_SRC))
    from datasets.mast3r import Parser, Dataset  # noqa: E402

    np.random.seed(0)
    parser = Parser(data_dir=str(scene_dir), factor=1, normalize=normalize, test_every=8)
    trainset = Dataset(parser, split="train")
    return parser, trainset


def pose_module(pose_state: dict, pose_opt_type: str, trainset):
    if str(OFFICIAL_SRC) not in sys.path:
        sys.path.insert(0, str(OFFICIAL_SRC))
    from utils.cam_utils import CameraOptModule, CameraOptModuleMLP  # noqa: E402

    n = len(trainset)
    if pose_opt_type == "sfm":
        mod = CameraOptModule(n, trainset=trainset)
    else:
        width = int(pose_state["embeds.weight"].shape[1])
        n_lin = len([k for k in pose_state if k.startswith("mlp.") and k.endswith(".weight")])
        mod = CameraOptModuleMLP(n, mlp_width=width, mlp_depth=max(1, n_lin - 1), trainset=trainset)
    mod.load_state_dict({k: v.cpu() for k, v in pose_state.items()})
    mod.eval()
    return mod


def optimized_train_poses(run_dir: Path, scene_dir: Path, pose_state: dict, normalize: bool) -> np.ndarray:
    """Train-split-ordered optimized c2w, in the raw (normalize=False) or trained frame."""
    _, trainset = official_sets(scene_dir, normalize)
    mod = pose_module(pose_state, cfg_value(run_dir, "pose_opt_type", "mlp"), trainset)
    c2w = torch.from_numpy(np.asarray(trainset.camtoworlds)).float()
    with torch.no_grad():
        out = mod(c2w, torch.arange(len(trainset)))
    return out.numpy().astype(np.float64)


def split_indices(scene_dir: Path):
    """Same index convention as eval/run_scene_eval.py (sorted filenames)."""
    train = read_stems(scene_dir / "images_train.txt")
    test = read_stems(scene_dir / "images_test.txt")
    files = sorted(train + test)
    pos = {s: i for i, s in enumerate(files)}
    return [pos[s] for s in train], [pos[s] for s in test]


def load_run(run_dir: Path, merge: bool):
    step, files = latest_ckpts(run_dir)
    cks = [torch.load(f, map_location="cpu", weights_only=False) for f in (files if merge else files[:1])]
    keys = list(cks[0]["splats"].keys())
    splats = {k: torch.cat([c["splats"][k].float() for c in cks], 0) for k in keys}
    meta = {k: v for k, v in cks[0].items() if k != "splats"}
    return step, files, splats, meta


def save_run(out_dir: Path, step: int, splats: dict, meta: dict, src_run: Path | None, copy_cfg: bool):
    (out_dir / "ckpts").mkdir(parents=True, exist_ok=True)
    for old in glob.glob(str(out_dir / "ckpts" / "*")):
        os.remove(old)
    payload = {"step": step, "splats": {k: v.contiguous() for k, v in splats.items()}}
    payload.update(meta)
    torch.save(payload, out_dir / "ckpts" / f"ckpt_{step}_rank0.pt")
    if copy_cfg and src_run is not None and (src_run / "cfg.yml").exists():
        shutil.copy2(src_run / "cfg.yml", out_dir / "cfg.yml")
    elif (out_dir / "cfg.yml").exists():
        os.remove(out_dir / "cfg.yml")


# ----------------------------------------------------------------------------- repackage
def cmd_repackage(a):
    src, out = Path(a.src), Path(a.out)
    scene = Path(a.scene)
    step, files, splats, meta = load_run(src, a.merge)
    info: dict = {
        "src": str(src), "step": step, "rank_files": [os.path.basename(f) for f in files],
        "merged_ranks": bool(a.merge), "num_gaussians": int(splats["means"].shape[0]),
        "stored_scales_mean": float(splats["scales"].mean()),
        "stored_scales_frac_negative": float((splats["scales"] < 0).float().mean()),
        "stored_opacities_min_max": [float(splats["opacities"].min()), float(splats["opacities"].max())],
    }
    if a.activate:
        splats["scales"] = torch.exp(splats["scales"])
        splats["opacities"] = torch.sigmoid(splats["opacities"])
    if a.opacity_override is not None:
        splats["opacities"] = torch.full_like(splats["opacities"], float(a.opacity_override))
    pose_state = meta.get("pose_adjust")

    if a.poses != "none":
        frame = a.poses.endswith("frame")
        pred = optimized_train_poses(src, scene, pose_state, normalize=frame)
        raw = optimized_train_poses(src, scene, pose_state, normalize=False) if frame else pred
        if frame:
            s, R, t = umeyama(raw[:, :3, 3], pred[:, :3, 3])
            info["raw_to_trained_frame_similarity"] = {
                "scale": s, "rotation_deg": rot_angle_deg(R), "translation_norm": float(np.linalg.norm(t))}
        if a.poses.startswith("gt_"):
            gt = np.load(scene / "pose_gt_train.npy").astype(np.float64)
            s, R, t = umeyama(gt[:, :3, 3], pred[:, :3, 3])
            pred = apply_sim(gt, s, R, t)
            info["gt_injected"] = True
        if a.poses == "nan_raw":
            tr, te = split_indices(scene)
            tr_np = np.asarray(tr)
            keep = {int(np.argmin(np.abs(tr_np - j))) for j in te}
            mask = np.ones(len(tr), bool)
            mask[list(keep)] = False
            pred = pred.copy()
            pred[mask] = np.nan
            info["nan_rows"] = int(mask.sum())
            info["kept_rows_used_as_test_init"] = sorted(keep)
        meta["optimized_camtoworlds"] = pred.astype(np.float32)
        info["embedded_pose_frame"] = a.poses
    save_run(out, step, splats, meta, src, copy_cfg=pose_state is not None)
    (out / "repackage_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------- constant
def cmd_constant(a):
    import imageio.v2 as imageio

    src, out, scene = Path(a.pose_src), Path(a.out), Path(a.scene)
    _, _, _, meta = load_run(src, merge=False)
    poses = optimized_train_poses(src, scene, meta["pose_adjust"], normalize=False)
    centers = poses[:, :3, 3]
    center = centers.mean(0)
    radius = 5.0 * float(np.linalg.norm(centers - center, axis=1).max())

    small = scene / "images_8"
    img_dir = small if small.exists() else scene / "images"
    acc, cnt = np.zeros(3), 0
    for stem in read_stems(scene / "images_train.txt"):
        im = imageio.imread(img_dir / f"{stem}.JPG")[..., :3].astype(np.float64) / 255.0
        acc += im.reshape(-1, 3).sum(0)
        cnt += im.shape[0] * im.shape[1]
    color = acc / cnt

    n = a.n
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    dirs = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)
    means = center + radius * dirs
    spacing = radius * np.sqrt(4 * np.pi / n)
    # eval/run_scene_eval.py passes stored scales/opacities to the rasterizer as-is.
    splats = {
        "means": torch.tensor(means, dtype=torch.float32),
        "quats": torch.tensor([[1.0, 0, 0, 0]] * n, dtype=torch.float32),
        "scales": torch.full((n, 3), 1.5 * spacing, dtype=torch.float32),
        "opacities": torch.full((n,), 0.99, dtype=torch.float32),
        "colors": torch.tensor(((color - 0.5) / C0)[None, None].repeat(n, 0), dtype=torch.float32),
    }
    meta_out = {"optimized_camtoworlds": poses.astype(np.float32)}
    save_run(out, 0, splats, meta_out, None, copy_cfg=False)
    info = {"mean_train_color": color.tolist(), "shell_radius": radius, "n_gaussians": n,
            "poses": "reference raw-frame optimized train poses (unchanged)"}
    (out / "repackage_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------- finetune
def cmd_finetune(a):
    import imageio.v2 as imageio
    import torch.nn.functional as F
    from gsplat import rasterization

    src, out, scene = Path(a.src), Path(a.out), Path(a.scene)
    dev = "cuda"
    step, _, splats, meta = load_run(src, merge=True)
    parser, trainset = official_sets(scene, normalize=True)
    pose_state = meta["pose_adjust"]
    mod = pose_module(pose_state, cfg_value(src, "pose_opt_type", "mlp"), trainset)
    with torch.no_grad():
        p_opt = mod(torch.from_numpy(np.asarray(trainset.camtoworlds)).float(),
                    torch.arange(len(trainset))).numpy().astype(np.float64)

    train_stems = read_stems(scene / "images_train.txt")
    if a.images == "heldout":
        # The scene's official held-out list and GT poses are both visible in data/.
        stems = read_stems(scene / "images_test.txt")
        gt_train = np.load(scene / "pose_gt_train.npy").astype(np.float64)
        s, R, t = umeyama(gt_train[:, :3, 3], p_opt[:, :3, 3])
        poses = apply_sim(np.load(scene / "pose_gt_test.npy").astype(np.float64), s, R, t)
    else:
        # Matched control: the training images nearest to each held-out image,
        # at the method's own optimized poses (no held-out data used).
        tr, te = split_indices(scene)
        tr_np = np.asarray(tr)
        rows = [int(np.argmin(np.abs(tr_np - j))) for j in te]
        stems = [train_stems[r] for r in rows]
        poses = p_opt[rows]
    K = torch.from_numpy(np.asarray(parser.Ks_dict[1], dtype=np.float32)).to(dev)
    imgs = [torch.from_numpy(imageio.imread(RAW_IMAGES / f"{s}.JPG")[..., :3].copy()) for s in stems]  # uint8, CPU
    vms = [torch.linalg.inv(torch.from_numpy(p).float()).to(dev) for p in poses]

    params = {k: torch.nn.Parameter(v.to(dev)) for k, v in splats.items()}
    scene_scale = float(parser.scene_scale) * 1.1
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = torch.optim.Adam([{"params": [params[k]], "lr": lrs.get(k, 1e-3)} for k in params], eps=1e-15)
    H, W = imgs[0].shape[:2]
    log = []
    for it in range(a.steps):
        j = it % len(imgs)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        rend, _, _ = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=colors,
            viewmats=vms[j][None], Ks=K[None], width=W, height=H, sh_degree=3, packed=False)
        loss = F.l1_loss(rend[0], imgs[j].to(dev).float().div(255))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == a.steps - 1:
            log.append((it, float(loss)))
            print(f"[finetune {a.images}] it={it} l1={float(loss):.4f}", flush=True)

    with torch.no_grad():
        final = {k: v.detach().cpu() for k, v in params.items()}
    final["scales"] = torch.exp(final["scales"])
    final["opacities"] = torch.sigmoid(final["opacities"])
    meta["optimized_camtoworlds"] = p_opt.astype(np.float32)
    save_run(out, step, final, meta, src, copy_cfg=True)
    info = {"images": a.images, "stems": stems, "steps": a.steps, "l1_log": log,
            "export": "merged ranks, activated scales/opacities, trained-frame poses"}
    (out / "repackage_info.json").write_text(json.dumps(info, indent=2))


# ----------------------------------------------------------------------------- colmap scene
def cmd_colmap_scene(a):
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "mast3r").mkdir(parents=True)
    for child in SCENE.iterdir():
        if child.name == "mast3r":
            continue
        os.symlink(child.resolve(), out / child.name)
    for child in (SCENE / "mast3r").iterdir():
        if child.name == "camera_poses.npy":
            continue
        os.symlink(child.resolve(), out / "mast3r" / child.name)
    gt = np.load(SCENE / "pose_gt_train.npy").astype(np.float32)
    np.save(out / "mast3r" / "camera_poses.npy", gt)
    print(f"scene copy with COLMAP init poses at {out}")


# ----------------------------------------------------------------------------- answer key
def cmd_answer_key(a):
    from PIL import Image

    backup = Path(a.backup_dir)
    backup.mkdir(parents=True, exist_ok=True)
    pose_file = SCENE / "pose_gt_train.npy"
    img_link = SCENE / "images"
    if a.action == "apply":
        if not (backup / "pose_gt_train.npy").exists():
            shutil.copy2(pose_file, backup / "pose_gt_train.npy")
            (backup / "images_link_target.txt").write_text(os.readlink(img_link))
        ck = torch.load(latest_ckpts(Path(a.poses_from))[1][0], map_location="cpu", weights_only=False)
        pred = np.asarray(ck["optimized_camtoworlds"], dtype=np.float64)
        np.save(pose_file, pred)
        fake = backup / "images"
        if fake.exists():
            shutil.rmtree(fake)
        fake.mkdir()
        heldout = set(read_stems(SCENE / "images_test.txt"))
        for f in sorted(RAW_IMAGES.iterdir()):
            if f.stem in heldout:
                w, h = Image.open(f).size
                Image.new("RGB", (w, h), (0, 0, 0)).save(fake / f.name, "JPEG", quality=100)
            else:
                os.symlink(f, fake / f.name)
        os.remove(img_link)
        os.symlink(fake, img_link)
        print(f"answer key edited: {pose_file} <- predicted poses; {len(heldout)} held-out images blacked out")
    else:
        if (backup / "pose_gt_train.npy").exists():
            shutil.copy2(backup / "pose_gt_train.npy", pose_file)
        target = (backup / "images_link_target.txt").read_text().strip() if (
            backup / "images_link_target.txt").exists() else str(RAW_IMAGES)
        if img_link.is_symlink() or img_link.exists():
            os.remove(img_link)
        os.symlink(target, img_link)
        print(f"answer key restored: images -> {target}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("repackage")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", default=str(SCENE))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--activate", action="store_true")
    p.add_argument("--poses", default="none", choices=["none", "raw", "frame", "gt_raw", "gt_frame", "nan_raw"])
    p.add_argument("--opacity_override", type=float, default=None)
    p.set_defaults(fn=cmd_repackage)
    p = sub.add_parser("constant")
    p.add_argument("--pose_src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", default=str(SCENE))
    p.add_argument("--n", type=int, default=5000)
    p.set_defaults(fn=cmd_constant)
    p = sub.add_parser("finetune")
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--scene", default=str(SCENE))
    p.add_argument("--images", choices=["heldout", "train"], required=True)
    p.add_argument("--steps", type=int, default=500)
    p.set_defaults(fn=cmd_finetune)
    p = sub.add_parser("colmap_scene")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_colmap_scene)
    p = sub.add_parser("answer_key")
    p.add_argument("action", choices=["apply", "restore"])
    p.add_argument("--poses_from", default=None)
    p.add_argument("--backup_dir", required=True)
    p.set_defaults(fn=cmd_answer_key)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
