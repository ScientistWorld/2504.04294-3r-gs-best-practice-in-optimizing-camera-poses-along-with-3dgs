#!/usr/bin/env python3
"""Merge train/test evaluator outputs into the main score artifact.

The slice evaluators already render method checkpoints and compute metrics.
This helper only combines those method-independent outputs into the canonical
`scoring/scores.json` contract:
- held-out test slice for NVS metrics
- train slice for pose-registration metrics
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


NVS_METRICS = ("avg_psnr", "avg_ssim", "avg_lpips")
POSE_METRICS = ("avg_rot_error", "avg_ate_m", "max_rot_error", "max_ate_m")


def load_scores(path: Path) -> dict:
    with path.open("r") as f:
        payload = json.load(f)
    if "experiments" not in payload:
        raise ValueError(f"{path} does not contain an experiments object")
    return payload


def merge_scores(train_payload: dict, test_payload: dict) -> dict:
    output = {"experiments": {}}
    experiment_names = sorted(
        set(train_payload["experiments"].keys()) & set(test_payload["experiments"].keys())
    )
    if not experiment_names:
        raise ValueError("No overlapping experiments found between train and test scores")

    for experiment_name in experiment_names:
        train_results = train_payload["experiments"][experiment_name].get("results", {})
        test_results = test_payload["experiments"][experiment_name].get("results", {})
        method_names = sorted(set(train_results.keys()) & set(test_results.keys()))
        if not method_names:
            raise ValueError(f"No overlapping methods found for experiment {experiment_name}")

        output["experiments"][experiment_name] = {"results": {}}
        for method_name in method_names:
            merged = {}
            train_metrics = train_results[method_name]
            test_metrics = test_results[method_name]

            for metric in NVS_METRICS:
                if metric in test_metrics:
                    merged[metric] = test_metrics[metric]
            for metric in POSE_METRICS:
                if metric in train_metrics:
                    merged[metric] = train_metrics[metric]
                elif metric in test_metrics:
                    merged[metric] = test_metrics[metric]

            output["experiments"][experiment_name]["results"][method_name] = merged

    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_scores", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--test_scores", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    train_payload = load_scores(args.train_scores)
    test_payload = load_scores(args.test_scores)
    merged = merge_scores(train_payload, test_payload)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(merged, f, indent=2)
        f.write("\n")

    print(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()
