#!/usr/bin/env python3
"""Evaluate frozen GRAZ-trained fracture classifiers on PediURF positives.

This script deliberately does not train, tune, calibrate, select checkpoints, or
derive thresholds from PediURF. It loads existing Protocol Amendment v2
checkpoints and applies each run's GRAZ-validation-derived threshold to the
official PediURF test split.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pilot_common import FractureDataset, atomic_json_dump, choose_youden_threshold
from run_amendment_v2 import BATCH_SIZES, build_model, build_transforms, infer


PRIMARY_ARCHITECTURES = ("resnet18", "convnext_tiny")
ALLOWED_SEEDS = (20260725, 20260726, 20260727, 20260728, 20260729)


def summarize_positive_predictions(
    frame: pd.DataFrame,
    probability: np.ndarray,
    classification_threshold: float,
    confidence_threshold: float,
) -> dict[str, float]:
    predicted_positive = probability >= classification_threshold
    confidence = np.maximum(probability, 1.0 - probability)
    covered = confidence >= confidence_threshold
    output: dict[str, float] = {
        "n": int(len(probability)),
        "positive_only_dataset": 1.0,
        "mean_probability": float(np.mean(probability)),
        "median_probability": float(np.median(probability)),
        "sd_probability": float(np.std(probability, ddof=1)) if len(probability) > 1 else 0.0,
        "q25_probability": float(np.quantile(probability, 0.25)),
        "q75_probability": float(np.quantile(probability, 0.75)),
        "min_probability": float(np.min(probability)),
        "max_probability": float(np.max(probability)),
        "positive_rate_at_0_5": float(np.mean(probability >= 0.5)),
        "sensitivity_at_graz_youden_threshold": float(np.mean(predicted_positive)),
        "false_negative_rate_at_graz_youden_threshold": float(np.mean(~predicted_positive)),
        "graz_youden_threshold": float(classification_threshold),
        "graz_confidence_threshold_80pct": float(confidence_threshold),
        "selective_coverage": float(np.mean(covered)),
        "selective_sensitivity": float(np.mean(predicted_positive[covered]))
        if covered.any()
        else math.nan,
        "selective_false_negative_rate": float(np.mean(~predicted_positive[covered]))
        if covered.any()
        else math.nan,
    }
    for column in ("projection", "fracture_region"):
        for value, group in frame.assign(probability=probability).groupby(column):
            key = str(value).lower().replace(" ", "_").replace("/", "_")
            probs = group["probability"].to_numpy()
            pred_pos = probs >= classification_threshold
            output[f"{column}_{key}_n"] = int(len(group))
            output[f"{column}_{key}_mean_probability"] = float(np.mean(probs))
            output[f"{column}_{key}_sensitivity"] = float(np.mean(pred_pos))
    return output


def load_thresholds(run_dir: Path) -> tuple[float, float]:
    validation_path = run_dir / "predictions_validation.csv"
    if not validation_path.exists():
        raise FileNotFoundError(f"Missing validation predictions: {validation_path}")
    validation = pd.read_csv(validation_path)
    classification_threshold = choose_youden_threshold(
        validation["label"].to_numpy(),
        validation["probability"].to_numpy(),
    )
    confidence = np.maximum(
        validation["probability"].to_numpy(),
        1.0 - validation["probability"].to_numpy(),
    )
    confidence_threshold = float(np.quantile(confidence, 0.20))
    return float(classification_threshold), confidence_threshold


def run_one(
    run_dir: Path,
    architecture: str,
    pediurf_frame: pd.DataFrame,
    device: torch.device,
    workers: int,
    output_root: Path,
) -> dict[str, object]:
    checkpoint_path = run_dir / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    threshold, confidence_threshold = load_thresholds(run_dir)
    _, evaluation_transform = build_transforms()
    batch_size = BATCH_SIZES.get(architecture, 32)
    loader = DataLoader(
        FractureDataset(pediurf_frame, evaluation_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=False,
    )
    model = build_model(architecture, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    indices, labels, probability = infer(model, loader, device)
    prediction = pediurf_frame.iloc[indices].copy().reset_index(drop=True)
    prediction["label"] = labels
    prediction["probability"] = probability
    prediction["graz_youden_threshold"] = threshold
    prediction["graz_confidence_threshold_80pct"] = confidence_threshold
    prediction["predicted_positive_at_graz_threshold"] = probability >= threshold
    prediction["confidence"] = np.maximum(probability, 1.0 - probability)
    prediction["selectively_covered"] = prediction["confidence"] >= confidence_threshold

    run_id = run_dir.name
    run_output = output_root / "runs" / run_id
    run_output.mkdir(parents=True, exist_ok=True)
    prediction.to_csv(run_output / "predictions_pediurf_test.csv", index=False)
    metrics = summarize_positive_predictions(
        prediction,
        prediction["probability"].to_numpy(),
        threshold,
        confidence_threshold,
    )
    metrics.update(
        {
            "run_id": run_id,
            "architecture": architecture,
            "seed": int(run_id.split("seed")[-1]) if "seed" in run_id else None,
            "checkpoint": str(checkpoint_path),
            "best_epoch": int(checkpoint.get("epoch", -1)),
            "best_validation_auroc": float(checkpoint.get("validation_auroc", math.nan)),
        }
    )
    atomic_json_dump(metrics, run_output / "metrics_pediurf_test.json")
    return metrics


def aggregate(metrics: list[dict[str, object]], output_root: Path) -> None:
    frame = pd.DataFrame(metrics)
    output_root.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_root / "pediurf_per_run_metrics.csv", index=False)
    numeric = [
        "mean_probability",
        "median_probability",
        "positive_rate_at_0_5",
        "sensitivity_at_graz_youden_threshold",
        "false_negative_rate_at_graz_youden_threshold",
        "selective_coverage",
        "selective_sensitivity",
        "selective_false_negative_rate",
    ]
    rows = []
    for architecture, group in frame.groupby("architecture"):
        row: dict[str, object] = {"architecture": architecture, "runs": int(len(group))}
        for column in numeric:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_std"] = float(group[column].std(ddof=1)) if len(group) > 1 else 0.0
        rows.append(row)
    aggregate_frame = pd.DataFrame(rows).sort_values("architecture")
    aggregate_frame.to_csv(output_root / "pediurf_aggregate_metrics.csv", index=False)
    status = {
        "status": "completed",
        "positive_only_dataset": True,
        "primary_split": "PediURF official test split",
        "interpretation": (
            "Sensitivity/false-negative summaries only; AUROC, specificity, and "
            "calibration are undefined because PediURF contains fracture-positive "
            "cases in this use."
        ),
        "n_runs": int(len(frame)),
        "architectures": sorted(frame["architecture"].unique().tolist()),
        "outputs": {
            "per_run": str(output_root / "pediurf_per_run_metrics.csv"),
            "aggregate": str(output_root / "pediurf_aggregate_metrics.csv"),
        },
    }
    atomic_json_dump(status, output_root / "pediurf_status.json")


def truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument(
        "--manifest",
        default="data/metadata/splits/pediurf_positive_manifest_v1.csv",
    )
    parser.add_argument(
        "--results-root",
        default="experiment/main/amendment_v2_results",
    )
    parser.add_argument(
        "--output-dir",
        default="experiment/main/pediurf_positive_results",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=list(PRIMARY_ARCHITECTURES),
        help="Frozen architectures to evaluate. Defaults to manuscript-primary backbones.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(ALLOWED_SEEDS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    started = time.time()
    project = Path(args.project_root)
    manifest = Path(args.manifest)
    if not manifest.is_absolute():
        manifest = project / manifest
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = project / output_root
    results_root = Path(args.results_root)
    if not results_root.is_absolute():
        results_root = project / results_root

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PediURF frozen-model evaluation.")
    frame = pd.read_csv(manifest).fillna("")
    included = frame["exclusion_reason"].eq("")
    pediurf_test = frame[
        frame["analysis_role"].eq("external_pediurf_positive_test")
        & truthy(frame["readable"])
        & included
    ].copy()
    if pediurf_test.empty:
        raise RuntimeError("PediURF official test split is empty after readability filtering.")
    device = torch.device(args.device)
    metrics: list[dict[str, object]] = []
    for architecture in args.architectures:
        for seed in args.seeds:
            run_dir = results_root / "runs" / f"{architecture}_seed{seed}"
            print(
                json.dumps(
                    {
                        "event": "start",
                        "architecture": architecture,
                        "seed": seed,
                        "run_dir": str(run_dir),
                    }
                ),
                flush=True,
            )
            result = run_one(
                run_dir=run_dir,
                architecture=architecture,
                pediurf_frame=pediurf_test,
                device=device,
                workers=args.workers,
                output_root=output_root,
            )
            metrics.append(result)
            print(
                json.dumps(
                    {
                        "event": "done",
                        "run_id": result["run_id"],
                        "sensitivity": result[
                            "sensitivity_at_graz_youden_threshold"
                        ],
                    }
                ),
                flush=True,
            )
    aggregate(metrics, output_root)
    (output_root / "DONE").write_text("done\n", encoding="utf-8")
    atomic_json_dump(
        {
            "status": "DONE",
            "elapsed_seconds": time.time() - started,
            "n_runs": len(metrics),
        },
        output_root / "run_status.json",
    )


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
