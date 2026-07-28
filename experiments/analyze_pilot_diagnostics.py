#!/usr/bin/env python3
"""Read-only diagnostics for the completed, frozen Pilot predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def summarize(frame: pd.DataFrame, threshold: float) -> dict[str, float]:
    probability = frame["probability"].to_numpy()
    label = frame["label"].to_numpy()
    confidence = np.maximum(probability, 1.0 - probability)
    prediction = probability >= threshold
    high = confidence >= 0.90
    return {
        "n": int(len(frame)),
        "prevalence": float(label.mean()),
        "predicted_positive_rate": float(prediction.mean()),
        "mean_probability_positive": float(probability[label == 1].mean()),
        "mean_probability_negative": float(probability[label == 0].mean()),
        "auroc": float(roc_auc_score(label, probability)),
        "auroc_if_probability_inverted": float(
            roc_auc_score(label, 1.0 - probability)
        ),
        "high_confidence_fraction": float(high.mean()),
        "high_confidence_error_rate": (
            float(np.mean(prediction[high] != label[high]))
            if high.any()
            else float("nan")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    args = parser.parse_args()

    project = Path(args.project_root)
    results = project / "experiment" / "main" / "pilot_results"
    manifest = pd.read_csv(
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv",
        low_memory=False,
    )
    metrics = json.loads((results / "p1_metrics.json").read_text(encoding="utf-8"))
    threshold = float(metrics["validation"]["classification_threshold"])

    frames = {
        name: pd.read_csv(results / f"predictions_{name}.csv")
        for name in ("validation", "internal_test", "external_primary")
    }
    diagnostic = {
        name: summarize(frame, threshold) for name, frame in frames.items()
    }

    external = frames["external_primary"].merge(
        manifest[
            [
                "path",
                "hardware",
                "multiscan",
                "frontal",
                "lateral",
                "oblique",
                "fracture_count",
            ]
        ],
        on="path",
        how="left",
        validate="one_to_one",
        suffixes=("", "_manifest"),
    )
    subgroup_rows = []
    for variable in ("hardware", "multiscan", "frontal", "lateral", "oblique"):
        for value, group in external.groupby(variable, dropna=False):
            positives = int(group["label"].sum())
            negatives = int(len(group) - positives)
            if positives < 20 or negatives < 20:
                continue
            subgroup_rows.append(
                {
                    "variable": variable,
                    "value": str(value),
                    "n": len(group),
                    "positives": positives,
                    "negatives": negatives,
                    "auroc": roc_auc_score(group["label"], group["probability"]),
                    "mean_probability": group["probability"].mean(),
                    "error_rate": np.mean(
                        (group["probability"] >= threshold) != group["label"]
                    ),
                }
            )
    subgroup = pd.DataFrame(subgroup_rows)
    subgroup.to_csv(results / "external_subgroup_diagnostics.csv", index=False)
    (results / "diagnostics.json").write_text(
        json.dumps(diagnostic, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(diagnostic, indent=2, ensure_ascii=False))
    print(subgroup.to_string(index=False))


if __name__ == "__main__":
    main()
