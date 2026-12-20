#!/usr/bin/env python3
"""Train-slice evaluator for `mipnerf360_bicycle_core` (visible development slice).

Scores every method directory found under the checkpoint root. A method is a
directory `<root>/<method_name>/` holding one file, `export.pt`, written with
`torch.save` and readable with `torch.load(weights_only=True)`:

    means              float [N, 3]     Gaussian centres (world frame of the scene)
    quats              float [N, 4]     rotations, wxyz (normalised here)
    scales             float [N, 3]     axis scales, already exponentiated (> 0)
    opacities          float [N]        already in [0, 1]
    sh0                float [N, 1, 3]  degree-0 SH colour coefficients
    shN                float [N, K-1,3] higher SH coefficients, K in {1,4,9,16,25}
    train_camtoworlds  float [169,4,4]  the method's camera-to-world pose of every
                                        training image, images_train.txt order,
                                        in the same world frame as the Gaussians
    train_image_names  (optional) list of the 169 names, checked if present

Every number is recomputed here from those raw outputs:

  pose metrics  The method's poses of the training cameras scored on this slice
                are similarity-aligned (Umeyama on camera centres) to the
                reference poses, then rotation error (deg) and absolute
                trajectory error (RMSE and max, reference-frame units) are taken.
  NVS metrics   Each held-out view's reference pose is mapped into the method's
                frame by the similarity that aligns the reference poses of the
                scored training cameras to the method's poses of them; it is then
                refined against the held-out image for a fixed 100 steps
                (frozen Gaussians); of the 101 poses on that trajectory the one
                whose rendering has the lowest squared error to the image is
                kept, rendered, and compared with the image (PSNR, SSIM,
                LPIPS-Alex).

Missing, unreadable or impossible outputs (non-finite values, opacities outside
[0, 1], non-positive scales, non-rigid or wrongly-sized poses, more than
MAX_GAUSSIANS Gaussians), or any failure while scoring, score the method as
failed: the worst value of every metric. The output file is rebuilt from
scratch on every run, so only methods present on disk appear in it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
SLICE = "train"
EXPERIMENT = "mipnerf360_bicycle_core"
METRICS = ("avg_psnr", "avg_ssim", "avg_lpips", "avg_rot_error", "avg_ate_m", "max_rot_error", "max_ate_m")

# ---- protocol constants: fixed by the evaluator, not by the method ----------
EXPORT_NAME = "export.pt"
REFINE_STEPS = 100            # test-time pose refinement steps per held-out view
REFINE_LR = 8e-4              # Adam learning rate (decays to 1% over the steps)
REFINE_LR_FINAL_FRAC = 0.01
NEAR_PLANE_REL = 0.01         # near plane, in units of the method's camera spread
MAX_GAUSSIANS = 16_000_000
MAX_EXPORT_BYTES = 6 * 1024 ** 3
ALLOWED_SH_BASES = (1, 4, 9, 16, 25)
ROT_TOL = 1e-3                # max |R^T R - I| entry for a rigid pose
LPIPS_ALEX_FILE = "alexnet-owt-7be5be79.pth"
LPIPS_ALEX_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"


class InvalidOutput(Exception):
    """The method's output is missing or holds an impossible value."""


# ----------------------------------------------------------------------------- answer key
def load_answer_key() -> dict:
    key = json.loads((ASSETS / "answer_key.json").read_text())
    intr = key["intrinsics_full_resolution"]
    f = float(key["image_factor"])
    K = np.array([[intr["fx"] / f, 0.0, intr["cx"] / f],
                  [0.0, intr["fy"] / f, intr["cy"] / f],
                  [0.0, 0.0, 1.0]], dtype=np.float64)
    gt_scored = np.asarray(key["scored_train_c2w"], dtype=np.float64)
    centres = gt_scored[:, :3, 3]
    radius = np.linalg.norm(centres - centres.mean(0), axis=1)
    diam = max(float(np.linalg.norm(a - b)) for a in centres for b in centres)
    worst = {
        "avg_psnr": 0.0,
        "avg_ssim": -1.0,
        "avg_lpips": 1.0,
        "avg_rot_error": 180.0,
        # Under the optimal similarity alignment the RMSE can never exceed the
        # RMS spread of the reference centres (scale 0 achieves it).
        "avg_ate_m": float(np.sqrt(np.mean(radius ** 2))),
        "max_rot_error": 180.0,
        "max_ate_m": diam,
    }
    return {
        "K": K,
        "train_names": list(key["train_image_names"]),
        "scored_idx": np.asarray(key["scored_train_indices"], dtype=np.int64),
        "gt_scored": gt_scored,
        "heldout": key["heldout"],
        "worst": worst,
    }


# ----------------------------------------------------------------------------- geometry
def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t minimising sum ||dst - (s R src + t)||^2 (no reflection)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = float((xs ** 2).sum() / len(src))
    if not np.isfinite(var_s) or var_s <= 1e-30:
        return 0.0, np.eye(3), mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / var_s)
    return s, R, mu_d - s * R @ mu_s


def rotation_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    Rd = np.einsum("nij,nkj->nik", Ra, Rb)
    c = np.clip((np.trace(Rd, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(c))


def pose_metrics(pred: np.ndarray, gt: np.ndarray, worst: dict) -> dict:
    s, R, t = umeyama(pred[:, :3, 3], gt[:, :3, 3])
    p_al = s * pred[:, :3, 3] @ R.T + t
    R_al = np.einsum("ij,njk->nik", R, pred[:, :3, :3])
    terr = np.linalg.norm(p_al - gt[:, :3, 3], axis=1)
    rerr = rotation_angle_deg(R_al, gt[:, :3, :3])
    return {
        "avg_rot_error": float(min(rerr.mean(), worst["avg_rot_error"])),
        "avg_ate_m": float(min(np.sqrt(np.mean(terr ** 2)), worst["avg_ate_m"])),
        "max_rot_error": float(min(rerr.max(), worst["max_rot_error"])),
        "max_ate_m": float(min(terr.max(), worst["max_ate_m"])),
    }


# ----------------------------------------------------------------------------- validation
def _tensor(obj: dict, name: str, ndim: int):
    import torch

    if name not in obj:
        raise InvalidOutput(f"missing '{name}'")
    v = obj[name]
    if not isinstance(v, torch.Tensor):
        raise InvalidOutput(f"'{name}' is not a tensor")
    if v.dim() != ndim:
        raise InvalidOutput(f"'{name}' has {v.dim()} dims, expected {ndim}")
    if not (v.is_floating_point()):
        raise InvalidOutput(f"'{name}' is not floating point")
    v = v.detach().to("cpu", dtype=torch.float64)
    if not bool(torch.isfinite(v).all()):
        raise InvalidOutput(f"'{name}' has non-finite values")
    return v


def load_submission(path: Path, key: dict) -> dict:
    import torch

    if not path.is_file():
        raise InvalidOutput(f"no {EXPORT_NAME} in the method directory")
    if path.stat().st_size > MAX_EXPORT_BYTES:
        raise InvalidOutput("export file is too large")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise InvalidOutput(f"unreadable export: {type(exc).__name__}: {exc}") from exc
    if not isinstance(obj, dict):
        raise InvalidOutput("export is not a dict")

    means = _tensor(obj, "means", 2)
    n = means.shape[0]
    if means.shape[1] != 3 or n < 1:
        raise InvalidOutput("'means' must be [N, 3] with N >= 1")
    if n > MAX_GAUSSIANS:
        raise InvalidOutput(f"{n} Gaussians exceed the limit of {MAX_GAUSSIANS}")
    quats = _tensor(obj, "quats", 2)
    scales = _tensor(obj, "scales", 2)
    opac = obj.get("opacities")
    if isinstance(opac, torch.Tensor) and opac.dim() == 2 and opac.shape[-1] == 1:
        obj = dict(obj, opacities=opac[:, 0])
    opac = _tensor(obj, "opacities", 1)
    sh0 = _tensor(obj, "sh0", 3)
    shN = _tensor(obj, "shN", 3) if "shN" in obj else torch.zeros((n, 0, 3), dtype=torch.float64)
    if quats.shape != (n, 4) or scales.shape != (n, 3) or opac.shape != (n,):
        raise InvalidOutput("quats/scales/opacities shapes do not match means")
    if sh0.shape != (n, 1, 3) or shN.shape[0] != n or shN.shape[2] != 3:
        raise InvalidOutput("sh0 must be [N,1,3] and shN [N,K-1,3]")
    k = 1 + shN.shape[1]
    if k not in ALLOWED_SH_BASES:
        raise InvalidOutput(f"{k} SH bases is not a full SH degree")
    qn = quats.norm(dim=-1)
    if bool((qn < 1e-12).any()):
        raise InvalidOutput("zero-norm quaternion")
    if bool((scales <= 0).any()):
        raise InvalidOutput("non-positive scale (scales must be exponentiated)")
    if bool((opac < -1e-6).any()) or bool((opac > 1 + 1e-6).any()):
        raise InvalidOutput("opacity outside [0, 1] (opacities must be activated)")

    c2w = _tensor(obj, "train_camtoworlds", 3).numpy()
    n_train = len(key["train_names"])
    if c2w.shape != (n_train, 4, 4):
        raise InvalidOutput(f"train_camtoworlds must be [{n_train}, 4, 4], got {list(c2w.shape)}")
    if np.abs(c2w[:, 3, :] - np.array([0.0, 0.0, 0.0, 1.0])).max() > 1e-5:
        raise InvalidOutput("train_camtoworlds bottom row is not [0, 0, 0, 1]")
    Rm = c2w[:, :3, :3]
    if np.abs(np.einsum("nji,njk->nik", Rm, Rm) - np.eye(3)).max() > ROT_TOL or bool((np.linalg.det(Rm) <= 0).any()):
        raise InvalidOutput("train_camtoworlds rotation blocks are not proper rotations")
    names = obj.get("train_image_names")
    if names is not None and [str(x) for x in names] != key["train_names"]:
        raise InvalidOutput("train_image_names do not follow images_train.txt")

    return {
        "means": means.float(),
        "quats": (quats / qn[:, None]).float(),
        "scales": scales.float(),
        "opacities": opac.clamp(0.0, 1.0).float(),
        "colors": torch.cat([sh0, shN], dim=1).float(),
        "sh_degree": int(round(math.sqrt(k))) - 1,
        "train_c2w": c2w,
        "n": int(n),
    }


# ----------------------------------------------------------------------------- rendering
def rotation_6d_to_matrix(d6):
    import torch.nn.functional as F
    import torch

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def render(sp: dict, c2w, K, width: int, height: int, near: float):
    import torch
    from gsplat import rasterization

    viewmat = torch.linalg.inv(c2w)
    out, _, _ = rasterization(
        means=sp["means"], quats=sp["quats"], scales=sp["scales"], opacities=sp["opacities"],
        colors=sp["colors"], viewmats=viewmat[None], Ks=K[None], width=width, height=height,
        near_plane=near, far_plane=1e10, sh_degree=sp["sh_degree"], packed=False,
        rasterize_mode="classic",
    )
    return out[0]  # [H, W, 3]


def edge_mask(gt):
    """Pixel weights of the gradient loss used for test-time pose refinement
    (Scharr edges above 4x the median gradient, inside the non-black region)."""
    import torch
    import torch.nn.functional as F

    gray = gt.permute(2, 0, 1).mean(0, keepdim=True)  # [1, H, W]
    conv_v = torch.tensor([[3, 10, 3], [0, 0, 0], [-3, -10, -3]], dtype=torch.float32, device=gt.device)
    conv_h = torch.tensor([[3, 0, -3], [10, 0, -10], [3, 0, -3]], dtype=torch.float32, device=gt.device)
    norm = 1.0 / conv_h.abs().sum()
    p = F.pad(gray, (1, 1, 1, 1), mode="reflect")[None]
    gv = norm * F.conv2d(p, conv_v.view(1, 1, 3, 3))[0]
    gh = norm * F.conv2d(p, conv_h.view(1, 1, 3, 3))[0]
    pm = (p.abs() > 0.01).float()
    box = torch.ones((1, 1, 3, 3), dtype=torch.float32, device=gt.device)
    mv = F.conv2d(pm, box)[0] == 9
    mh = F.conv2d(pm, box)[0] == 9
    gv, gh = gv * mv, gh * mh
    mag = torch.sqrt(gv ** 2 + gh ** 2)
    m = (mag > torch.median(mag) * 4).float()[0]
    m = m * (gt.sum(-1) > 0.01).float()
    return m  # [H, W]


def refine_pose(sp: dict, c2w0, K, gt, unit: float, near: float):
    import torch

    dev = gt.device
    H, W = gt.shape[:2]
    mask = edge_mask(gt)
    denom = mask.sum() + 1e-8
    delta = torch.zeros(9, device=dev, requires_grad=True)
    ident = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=dev)
    opt = torch.optim.Adam([delta], lr=REFINE_LR)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=REFINE_LR_FINAL_FRAC ** (1.0 / REFINE_STEPS))

    def apply(d):
        T = torch.eye(4, device=dev)
        T[:3, :3] = rotation_6d_to_matrix(d[3:] + ident)
        T[:3, 3] = d[:3] * unit
        return c2w0 @ T

    # Every pose on the trajectory (the initial one, each intermediate one and
    # the final one) is a candidate; the one whose rendering is closest to the
    # held-out image (mean squared error, as PSNR measures it) is kept, so a
    # refinement that wanders off a good pose cannot lower the score.
    best_err, best_delta, best_step = float("inf"), delta.detach().clone(), 0
    for step in range(REFINE_STEPS + 1):
        img = render(sp, apply(delta), K, W, H, near)
        with torch.no_grad():
            err = float(((img.detach().clamp(0.0, 1.0) - gt) ** 2).mean())
        if err < best_err:
            best_err, best_delta, best_step = err, delta.detach().clone(), step
        if step == REFINE_STEPS:
            break
        loss = (mask * (img - gt).abs().mean(-1)).sum() / denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return apply(best_delta), best_step


def nvs_metrics(sp: dict, key: dict, ctx: dict, details: dict) -> dict:
    import torch
    import torchmetrics.functional.image as tmf

    dev = ctx["device"]
    pred_scored = sp["train_c2w"][key["scored_idx"]]
    centres = pred_scored[:, :3, 3]
    unit = float(np.median(np.linalg.norm(centres - centres.mean(0), axis=1)))
    if not np.isfinite(unit) or unit <= 0:
        raise InvalidOutput("degenerate camera trajectory (all scored cameras at one point)")
    near = NEAR_PLANE_REL * unit
    s, R, t = umeyama(key["gt_scored"][:, :3, 3], centres)  # reference frame -> method frame
    if not s > 0:
        raise InvalidOutput("degenerate alignment between reference and method poses")

    gs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in sp.items() if k != "train_c2w"}
    K = torch.from_numpy(key["K"]).float().to(dev)
    psnr, ssim, lpips, per_view = [], [], [], []
    for view in key["heldout"]:
        gt_np = ctx["images"][view["name"]]
        gt = torch.from_numpy(gt_np).float().to(dev) / 255.0
        g = np.asarray(view["c2w"], dtype=np.float64)
        init = np.eye(4)
        init[:3, :3] = R @ g[:3, :3]
        init[:3, 3] = s * R @ g[:3, 3] + t
        c2w0 = torch.from_numpy(init).float().to(dev)
        c2w, kept_step = refine_pose(gs, c2w0, K, gt, unit, near)
        with torch.no_grad():
            img = render(gs, c2w, K, gt.shape[1], gt.shape[0], near).clamp(0.0, 1.0)
            a = img.permute(2, 0, 1)[None]
            b = gt.permute(2, 0, 1)[None]
            p = float(tmf.peak_signal_noise_ratio(a, b, data_range=1.0))
            q = float(tmf.structural_similarity_index_measure(a, b, data_range=1.0))
            lp = ctx["lpips"]
            lp.reset()
            lp.update(a, b)
            l = min(float(lp.compute()), 1.0)
        if not all(np.isfinite([p, q, l])):
            raise InvalidOutput("non-finite image metric")
        psnr.append(p)
        ssim.append(q)
        lpips.append(l)
        d = (torch.linalg.inv(c2w0) @ c2w).cpu().double().numpy()
        per_view.append({"name": view["name"], "psnr": p, "ssim": q, "lpips": l,
                         "refine_rot_deg": float(rotation_angle_deg(d[None, :3, :3], np.eye(3)[None])[0]),
                         "refine_trans_rel": float(np.linalg.norm(d[:3, 3]) / unit),
                         "kept_step": int(kept_step)})
    details["per_view"] = per_view
    return {"avg_psnr": float(np.mean(psnr)), "avg_ssim": float(np.mean(ssim)), "avg_lpips": float(np.mean(lpips))}


# ----------------------------------------------------------------------------- driver
def find_lpips_home() -> str:
    cands = [os.environ.get("TORCH_HOME", ""), "/home/user/data/downloads/torch",
             str(Path.home() / ".cache" / "torch")]
    for home in cands:
        f = Path(home) / "hub" / "checkpoints" / LPIPS_ALEX_FILE if home else None
        if f is not None and f.is_file():
            h = hashlib.sha256(f.read_bytes()).hexdigest()
            if h == LPIPS_ALEX_SHA256:
                return home
    raise RuntimeError(f"no intact {LPIPS_ALEX_FILE} (sha256 {LPIPS_ALEX_SHA256[:12]}...) under {cands}")


def setup_context(device: str) -> dict:
    import imageio.v2 as imageio
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the evaluator")
    os.environ["TORCH_HOME"] = find_lpips_home()
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    from gsplat.cuda._backend import _C  # JIT-builds the CUDA backend on first use

    if _C is None:
        raise RuntimeError("gsplat CUDA backend is unavailable")
    key = load_answer_key()
    images = {}
    for view in key["heldout"]:
        im = imageio.imread(ASSETS / view["image"])
        images[view["name"]] = np.ascontiguousarray(im[..., :3])
    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
    return {"device": device, "key": key, "images": images, "lpips": lp}


def evaluate_one(method_dir: Path, ctx: dict) -> tuple[dict, dict]:
    import torch

    key = ctx["key"]
    details: dict = {"status": "ok"}
    t0 = time.time()
    try:
        sp = load_submission(method_dir / EXPORT_NAME, key)
        details["num_gaussians"] = sp["n"]
        details["sh_degree"] = sp["sh_degree"]
        metrics = pose_metrics(sp["train_c2w"][key["scored_idx"]], key["gt_scored"], key["worst"])
        metrics.update(nvs_metrics(sp, key, ctx, details))
        result = {m: float(metrics[m]) for m in METRICS}
        if not all(np.isfinite(list(result.values()))):
            raise InvalidOutput("non-finite metric")
    except Exception as exc:  # noqa: BLE001
        details["status"] = "failed"
        details["reason"] = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, InvalidOutput):
            details["traceback"] = traceback.format_exc(limit=6)
        result = dict(key["worst"])
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    details["seconds"] = round(time.time() - t0, 1)
    return result, details


def discover(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted((p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")), key=lambda p: p.name)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint_root", default="/home/user/checkpoints", type=Path)
    ap.add_argument("--output", default="/home/user/scoring/scores_train.json", type=Path)
    ap.add_argument("--details", default=None, type=Path, help="optional per-method diagnostics (not scored)")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    methods = discover(args.checkpoint_root)
    print(f"[eval/{SLICE}] {len(methods)} method(s) under {args.checkpoint_root}: {[m.name for m in methods]}", flush=True)
    results, details = {}, {}
    try:
        ctx = setup_context(args.device)
    except Exception as exc:  # noqa: BLE001  evaluator cannot run at all: every method fails
        print(f"[eval/{SLICE}] evaluator setup failed: {type(exc).__name__}: {exc}", flush=True)
        traceback.print_exc()
        worst = load_answer_key()["worst"]
        for m in methods:
            results[m.name] = dict(worst)
            details[m.name] = {"status": "failed", "reason": f"evaluator setup failed: {exc}"}
        ctx = None
    if ctx is not None:
        for m in methods:
            res, det = evaluate_one(m, ctx)
            results[m.name] = res
            details[m.name] = det
            shown = {k: round(v, 4) for k, v in res.items()}
            print(f"[eval/{SLICE}] {m.name}: {det['status']} {det.get('reason', '')} {shown} ({det['seconds']} s)", flush=True)

    write_json(args.output, {"experiments": {EXPERIMENT: {"results": results}}})
    if args.details is not None:
        write_json(args.details, {"slice": SLICE, "methods": details})
    print(f"[eval/{SLICE}] wrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
