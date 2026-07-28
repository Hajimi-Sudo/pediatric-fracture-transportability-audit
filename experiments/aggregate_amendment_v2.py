#!/usr/bin/env python3
"""Aggregate all protocol-approved Amendment v2 runs without selecting winners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ARCHITECTURES = (
    "resnet18",
    "convnext_tiny",
    "densenet121",
    "efficientnet_b0",
    "swin_tiny",
)
SEEDS = (20260725, 20260726, 20260727, 20260728, 20260729)
DATASETS = (
    "validation",
    "internal_test",
    "fracatlas_known_benchmark",
    "ortho_secondary",
)
METRICS = (
    "auroc",
    "auprc",
    "brier",
    "ece_15",
    "calibration_intercept",
    "calibration_slope",
    "sensitivity",
    "specificity",
    "error_rate",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    root = (
        Path(args.project_root)
        / "experiment"
        / "main"
        / "amendment_v2_results"
    )
    rows: list[dict[str, object]] = []
    missing: list[str] = []
    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            run_id = f"{architecture}_seed{seed}"
            path = root / "runs" / run_id / "metrics.json"
            if not path.exists():
                missing.append(run_id)
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            for dataset in DATASETS:
                row: dict[str, object] = {
                    "architecture": architecture,
                    "seed": seed,
                    "dataset": dataset,
                }
                row.update({metric: payload[dataset][metric] for metric in METRICS})
                rows.append(row)
    if missing and not args.allow_incomplete:
        raise RuntimeError(f"Missing protocol runs: {missing}")

    per_run = pd.DataFrame(rows)
    root.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(root / "per_run_metrics.csv", index=False)
    summary = (
        per_run.groupby(["architecture", "dataset"])[list(METRICS)]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in column if part).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    summary.to_csv(root / "aggregate_metrics.csv", index=False)
    status = {
        "expected_runs": len(ARCHITECTURES) * len(SEEDS),
        "completed_runs": len(ARCHITECTURES) * len(SEEDS) - len(missing),
        "missing_runs": missing,
        "selection_rule": "none; all protocol-approved runs reported",
    }
    (root / "aggregate_status.json").write_text(
        json.dumps(status, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
