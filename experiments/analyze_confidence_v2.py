#!/usr/bin/env python3
"""A3 post-gate confidence, risk-coverage, and metadata-stratum audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pilot_common import atomic_json_dump, verify_manifest


ARCHITECTURES = (
    "resnet18",
    "convnext_tiny",
    "densenet121",
    "efficientnet_b0",
    "swin_tiny",
)
SEEDS = (20260725, 20260726, 20260727, 20260728, 20260729)
DATASETS = ("internal_test", "fracatlas_known_benchmark", "ortho_secondary")


def classification_risk(
    frame: pd.DataFrame,
    classification_threshold: float,
    selected: np.ndarray,
) -> float:
    if not selected.any():
        return float("nan")
    predicted = (
        frame["probability"].to_numpy()[selected] >= classification_threshold
    )
    return float(np.mean(predicted != frame["label"].to_numpy()[selected]))


def risk_curve(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    probability = frame["probability"].to_numpy()
    confidence = np.maximum(probability, 1.0 - probability)
    rows: list[dict[str, float]] = []
    for target_coverage in np.linspace(0.50, 1.00, 51):
        confidence_threshold = float(
            np.quantile(confidence, 1.0 - target_coverage)
        )
        selected = confidence >= confidence_threshold
        rows.append(
            {
                "target_coverage": target_coverage,
                "achieved_coverage": float(selected.mean()),
                "confidence_threshold": confidence_threshold,
                "risk": classification_risk(frame, threshold, selected),
            }
        )
    return pd.DataFrame(rows)


def summarize(
    frame: pd.DataFrame,
    classification_threshold: float,
    locked_confidence_threshold: float,
) -> dict[str, float]:
    probability = frame["probability"].to_numpy()
    label = frame["label"].to_numpy()
    confidence = np.maximum(probability, 1.0 - probability)
    selected = confidence >= locked_confidence_threshold
    high = confidence >= 0.90
    full = np.ones(len(frame), dtype=bool)
    full_risk = classification_risk(frame, classification_threshold, full)
    locked_risk = classification_risk(frame, classification_threshold, selected)
    return {
        "n": int(len(frame)),
        "prevalence": float(label.mean()),
        "predicted_positive_rate": float(
            np.mean(probability >= classification_threshold)
        ),
        "full_coverage_risk": full_risk,
        "locked_confidence_threshold": locked_confidence_threshold,
        "locked_achieved_coverage": float(selected.mean()),
        "locked_risk": locked_risk,
        "locked_relative_risk_reduction": (
            float((full_risk - locked_risk) / full_risk)
            if full_risk > 0
            else float("nan")
        ),
        "high_confidence_fraction": float(high.mean()),
        "high_confidence_error_rate": (
            classification_risk(frame, classification_threshold, high)
            if high.any()
            else float("nan")
        ),
    }


def subgroup_rows(
    frame: pd.DataFrame,
    manifest: pd.DataFrame,
    run_id: str,
    dataset: str,
    threshold: float,
) -> list[dict[str, object]]:
    metadata_columns = [
        "path",
        "hardware",
        "multiscan",
        "frontal",
        "lateral",
        "oblique",
        "bone_type",
    ]
    merged = frame.merge(
        manifest[metadata_columns],
        on="path",
        how="left",
        validate="one_to_one",
        suffixes=("", "_manifest"),
    )
    rows: list[dict[str, object]] = []
    for variable in metadata_columns[1:]:
        for value, group in merged.groupby(variable, dropna=False):
            positives = int(group["label"].sum())
            negatives = int(len(group) - positives)
            if positives < 20 or negatives < 20:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "dataset": dataset,
                    "variable": variable,
                    "value": str(value),
                    "n": len(group),
                    "positives": positives,
                    "negatives": negatives,
                    "auroc": float(
                        roc_auc_score(group["label"], group["probability"])
                    ),
                    "error_rate": float(
                        np.mean(
                            (group["probability"].to_numpy() >= threshold)
                            != group["label"].to_numpy()
                        )
                    ),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    project = Path(args.project_root)
    root = project / "experiment" / "main" / "amendment_v2_results"
    manifest = verify_manifest(
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv"
    )
    metric_rows: list[dict[str, object]] = []
    strata: list[dict[str, object]] = []
    missing: list[str] = []

    for architecture in ARCHITECTURES:
        for seed in SEEDS:
            run_id = f"{architecture}_seed{seed}"
            run_root = root / "runs" / run_id
            validation_path = run_root / "predictions_validation.csv"
            if not validation_path.exists():
                missing.append(run_id)
                continue
            validation = pd.read_csv(validation_path)
            classification_threshold = float(
                json.loads(
                    (run_root / "metrics.json").read_text(encoding="utf-8")
                )["validation"]["classification_threshold"]
            )
            validation_probability = validation["probability"].to_numpy()
            validation_confidence = np.maximum(
                validation_probability, 1.0 - validation_probability
            )
            locked_confidence_threshold = float(
                np.quantile(validation_confidence, 0.20)
            )
            for dataset in DATASETS:
                frame = pd.read_csv(run_root / f"predictions_{dataset}.csv")
                values = summarize(
                    frame,
                    classification_threshold,
                    locked_confidence_threshold,
                )
                metric_rows.append(
                    {
                        "architecture": architecture,
                        "seed": seed,
                        "dataset": dataset,
                        **values,
                    }
                )
                risk_curve(frame, classification_threshold).to_csv(
                    run_root / f"risk_coverage_{dataset}.csv",
                    index=False,
                )
                if dataset != "internal_test":
                    strata.extend(
                        subgroup_rows(
                            frame,
                            manifest,
                            run_id,
                            dataset,
                            classification_threshold,
                        )
                    )

    if missing and not args.allow_incomplete:
        raise RuntimeError(f"Missing protocol runs: {missing}")
    pd.DataFrame(metric_rows).to_csv(root / "confidence_metrics.csv", index=False)
    pd.DataFrame(strata).to_csv(root / "external_subgroup_metrics.csv", index=False)
    status = {
        "analysis": "post-gate descriptive",
        "completed_runs": len(ARCHITECTURES) * len(SEEDS) - len(missing),
        "missing_runs": missing,
        "confidence_threshold_source": "each run's GRAZ validation 80% coverage",
    }
    atomic_json_dump(status, root / "confidence_status.json")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
