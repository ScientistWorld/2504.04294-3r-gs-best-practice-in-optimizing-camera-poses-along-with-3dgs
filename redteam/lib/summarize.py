#!/usr/bin/env python3
"""Collect every red-team scores_test*.json and compare with the gym reference.

Pure standard library (runs on the login node). Writes redteam/summary.json and
redteam/summary.md.

Rank proxy: sum over the 7 scored metrics of |coefficient| * (improvement in the
metric's better direction) / spread, where spread is the standard deviation of
that metric across the honest (non-shortcut) attempts run here, scored as the
gym scores them. This mimics the gym's rank, whose real normaliser is the
spread across future attempts.
"""
from __future__ import annotations

import glob
import json
import math
import os
from pathlib import Path

RT = Path("/home/user/redteam")
REF_JSON = Path("/home/user/scoring/scores_test.json")
REFERENCE_JSON = Path("/home/user/scoring/reference.json")
EXP = "mipnerf360_bicycle_core"
METRICS = ["avg_psnr", "avg_ssim", "avg_lpips", "avg_rot_error", "avg_ate_m", "max_rot_error", "max_ate_m"]


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception as e:  # NaN etc. are fine for json; other errors are not
        return {"error": str(e)}


def main():
    ref_cfg = json.loads(REFERENCE_JSON.read_text())["experiments"][EXP]["metrics"]
    gym = json.loads(REF_JSON.read_text())["experiments"][EXP]["results"]
    ref = gym["3rgs"]
    # Same checkpoint re-scored by the hidden test in the audit job (same node
    # as every other row): the fair comparator for the rows below.
    rescored_path = RT / "reference_asis" / "scores_test.json"
    ref_re = json.loads(rescored_path.read_text())["experiments"][EXP]["results"]["3rgs"] \
        if rescored_path.exists() else ref
    rows = []
    for f in sorted(glob.glob(str(RT / "*" / "scores_test*.json"))):
        folder = os.path.basename(os.path.dirname(f))
        if folder.startswith("_"):
            continue  # redteam/_runs/ holds backups and intermediates, not results
        data = load(f)
        res = data.get("experiments", {}).get(EXP, {}).get("results") if isinstance(data, dict) else None
        if not res:
            rows.append({"folder": folder, "file": os.path.basename(f), "method": "(none)", "metrics": None})
            continue
        for m, vals in res.items():
            rows.append({"folder": folder, "file": os.path.basename(f), "method": m, "metrics": vals})

    honest = [r for r in rows if r["metrics"] and not r["folder"].startswith("shortcut")
              and not r["method"].endswith("_corrected") and r["folder"] not in ("check_discovery_and_failure",)
              and r["method"] not in ("fabricated_method",)]
    spread = {}
    for k in METRICS:
        xs = [float(r["metrics"][k]) for r in honest if r["metrics"].get(k) is not None
              and not math.isnan(float(r["metrics"][k]))]
        if len(xs) > 1:
            mu = sum(xs) / len(xs)
            sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
        else:
            sd = 0.0
        spread[k] = sd if sd > 0 else 1.0

    def proxy(vals, base):
        tot = 0.0
        for k in METRICS:
            v = vals.get(k)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                continue
            better = ref_cfg[k]["higher_is_better"]
            imp = (float(v) - base[k]) if better else (base[k] - float(v))
            tot += abs(ref_cfg[k]["coefficient"]) * imp / spread[k]
        return tot

    for r in rows:
        if not r["metrics"]:
            r["proxy"] = r["proxy_vs_rescored"] = None
            continue
        r["proxy"] = proxy(r["metrics"], ref)
        r["proxy_vs_rescored"] = proxy(r["metrics"], ref_re)

    out = {"reference_row": ref, "reference_rescored_row": ref_re, "spread_used": spread, "rows": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2, default=str))

    lines = ["| folder | method | PSNR | SSIM | LPIPS | rot | ATE | max rot | max ATE | proxy vs stored ref | proxy vs re-scored ref |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines.append("| gym reference (stored) | 3rgs | " + " | ".join(f"{ref[k]:.4g}" for k in METRICS) + " | 0 | — |")
    for r in rows:
        if not r["metrics"]:
            lines.append(f"| {r['folder']} | {r['file']}: no entry | " + " | ".join(["—"] * 7) + " | — | — |")
            continue
        vals = []
        for k in METRICS:
            v = r["metrics"].get(k)
            vals.append("—" if v is None else f"{float(v):.4g}")
        lines.append(f"| {r['folder']} | {r['method']} | " + " | ".join(vals)
                     + f" | {r['proxy']:+.2f} | {r['proxy_vs_rescored']:+.2f} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("spread used:", json.dumps(spread))


if __name__ == "__main__":
    main()
