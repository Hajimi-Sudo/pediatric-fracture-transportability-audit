#!/usr/bin/env python3
"""P2: locked selective-prediction analysis from P1 prediction files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pilot_common import SEED, atomic_json_dump


def classification_risk(
    frame: pd.DataFrame,
    classification_threshold: float,
    selected: np.ndarray | None = None,
) -> float:
    if selected is None:
        selected = np.ones(len(frame), dtype=bool)
    if not selected.any():
        return float("nan")
    prediction = (
        frame["probability"].to_numpy()[selected] >= classification_threshold
    )
    labels = frame["label"].to_numpy()[selected]
    return float(np.mean(prediction != labels))


def selective_metrics(
    frame: pd.DataFrame,
    classification_threshold: float,
    locked_confidence_threshold: float,
) -> dict[str, float]:
    probability = frame["probability"].to_numpy()
    confidence = np.maximum(probability, 1.0 - probability)
    full_risk = classification_risk(frame, classification_threshold)
    locked_selected = confidence >= locked_confidence_threshold
    locked_risk = classification_risk(
        frame, classification_threshold, locked_selected
    )
    return {
        "n": int(len(frame)),
        "full_coverage_risk": full_risk,
        "locked_confidence_threshold": locked_confidence_threshold,
        "locked_achieved_coverage": float(locked_selected.mean()),
        "locked_risk": locked_risk,
        "locked_relative_risk_reduction": (
            float((full_risk - locked_risk) / full_risk)
            if full_risk > 0
            else float("nan")
        ),
        "threshold_source": "GRAZ_validation_80_percent_coverage",
    }


def threshold_bootstrap(
    validation: pd.DataFrame, iterations: int
) -> dict[str, object]:
    rng = np.random.default_rng(SEED + 10)
    patient_ids = validation["patient_id"].astype(str).unique()
    rows = {
        patient_id: validation.index[
            validation["patient_id"].astype(str).eq(patient_id)
        ].to_numpy()
        for patient_id in patient_ids
    }
    thresholds = []
    for _ in range(iterations):
        sampled = rng.choice(patient_ids, size=len(patient_ids), replace=True)
        indices = np.concatenate([rows[patient_id] for patient_id in sampled])
        probability = validation.loc[indices, "probability"].to_numpy()
        confidence = np.maximum(probability, 1.0 - probability)
        thresholds.append(float(np.quantile(confidence, 0.20)))
    array = np.asarray(thresholds)
    return {
        "iterations": iterations,
        "median": float(np.median(array)),
        "ci95": [
            float(np.quantile(array, 0.025)),
            float(np.quantile(array, 0.975)),
        ],
        "standard_deviation": float(np.std(array, ddof=1)),
    }


def risk_coverage_curve(
    frame: pd.DataFrame, classification_threshold: float
) -> pd.DataFrame:
    probability = frame["probability"].to_numpy()
    confidence = np.maximum(probability, 1.0 - probability)
    rows = []
    for target_coverage in np.linspace(0.50, 1.00, 51):
        threshold = float(np.quantile(confidence, 1.0 - target_coverage))
        selected = confidence >= threshold
        rows.append(
            {
                "target_coverage": target_coverage,
                "achieved_coverage": float(selected.mean()),
                "confidence_threshold": threshold,
                "risk": classification_risk(
                    frame, classification_threshold, selected
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--threshold-bootstrap-iterations", type=int, default=2000)
    args = parser.parse_args()

    project = Path(args.project_root)
    output = project / "experiment" / "main" / "pilot_results"
    required = [
        output / "P1_DONE",
        output / "p1_metrics.json",
        output / "predictions_validation.csv",
        output / "predictions_internal_test.csv",
        output / "predictions_external_primary.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"P1 outputs missing: {missing}")

    p1_metrics = json.loads(
        (output / "p1_metrics.json").read_text(encoding="utf-8")
    )
    classification_threshold = float(
        p1_metrics["validation"]["classification_threshold"]
    )
    frames = {
        name: pd.read_csv(output / f"predictions_{name}.csv")
        for name in ("validation", "internal_test", "external_primary")
    }
    validation_probability = frames["validation"]["probability"].to_numpy()
    validation_confidence = np.maximum(
        validation_probability, 1.0 - validation_probability
    )
    locked_confidence_threshold = float(
        np.quantile(validation_confidence, 0.20)
    )

    metrics = {
        name: selective_metrics(
            frame, classification_threshold, locked_confidence_threshold
        )
        for name, frame in frames.items()
    }
    metrics["validation_threshold_bootstrap"] = threshold_bootstrap(
        frames["validation"], args.threshold_bootstrap_iterations
    )
    for name, frame in frames.items():
        curve = risk_coverage_curve(frame, classification_threshold)
        curve.to_csv(output / f"risk_coverage_{name}.csv", index=False)

    external_reduction = metrics["external_primary"][
        "locked_relative_risk_reduction"
    ]
    metrics["signal_gate"] = {
        "external_auroc_at_least_0_70": (
            p1_metrics["external_primary"]["auroc"] >= 0.70
        ),
        "external_auroc_below_0_65_stop": (
            p1_metrics["external_primary"]["auroc"] < 0.65
        ),
        "absolute_auroc_gap_at_least_0_05": (
            abs(p1_metrics["cross_domain"]["auroc_gap_external_minus_internal"])
            >= 0.05
        ),
        "ece_increase_at_least_0_03": (
            p1_metrics["cross_domain"]["ece_increase_external_minus_internal"]
            >= 0.03
        ),
        "locked_threshold_error_reduction_at_least_20_percent": (
            external_reduction >= 0.20
        ),
        "pilot_feasibility_pass": (
            p1_metrics["external_primary"]["auroc"] >= 0.70
        ),
    }
    atomic_json_dump(metrics, output / "p2_selective_metrics.json")
    (output / "P2_DONE").write_text("done\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
