#!/usr/bin/env python3
"""Final post-gate reporting: paired image bootstrap CIs and calibration plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ARCHITECTURES = (
    "resnet18",
    "convnext_tiny",
    "densenet121",
    "efficientnet_b0",
    "swin_tiny",
)
SEEDS = (20260725, 20260726, 20260727, 20260728, 20260729)
EXTERNAL_DATASETS = ("fracatlas_known_benchmark", "ortho_secondary")


def load_prediction_matrix(
    root: Path, architecture: str, dataset: str
) -> tuple[pd.DataFrame, np.ndarray]:
    reference: pd.DataFrame | None = None
    probabilities: list[np.ndarray] = []
    for seed in SEEDS:
        path = (
            root
            / "runs"
            / f"{architecture}_seed{seed}"
            / f"predictions_{dataset}.csv"
        )
        frame = pd.read_csv(path).sort_values(["image_id", "path"]).reset_index(drop=True)
        if reference is None:
            reference = frame[["image_id", "path", "label"]].copy()
        else:
            if not reference.equals(frame[["image_id", "path", "label"]]):
                raise RuntimeError(
                    f"Prediction alignment changed for {architecture}/{dataset}/{seed}"
                )
        probabilities.append(frame["probability"].to_numpy())
    assert reference is not None
    return reference, np.vstack(probabilities)


def paired_image_bootstrap(
    labels: np.ndarray,
    probability_matrix: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = len(labels)
    distributions = {"auroc": [], "auprc": [], "brier": []}
    for _ in range(iterations):
        indices = rng.integers(0, n, size=n)
        sampled_labels = labels[indices]
        if np.unique(sampled_labels).size < 2:
            continue
        seed_values = {"auroc": [], "auprc": [], "brier": []}
        for probability in probability_matrix:
            sampled_probability = probability[indices]
            seed_values["auroc"].append(
                roc_auc_score(sampled_labels, sampled_probability)
            )
            seed_values["auprc"].append(
                average_precision_score(sampled_labels, sampled_probability)
            )
            seed_values["brier"].append(
                brier_score_loss(sampled_labels, sampled_probability)
            )
        for metric in distributions:
            distributions[metric].append(float(np.mean(seed_values[metric])))
    result: dict[str, object] = {
        "iterations_requested": iterations,
        "iterations_valid": len(distributions["auroc"]),
        "estimand": "mean metric across five fixed seeds; paired image bootstrap",
        "patient_clustering_corrected": False,
    }
    for metric, values in distributions.items():
        array = np.asarray(values)
        point_values = []
        for probability in probability_matrix:
            if metric == "auroc":
                point_values.append(roc_auc_score(labels, probability))
            elif metric == "auprc":
                point_values.append(average_precision_score(labels, probability))
            else:
                point_values.append(brier_score_loss(labels, probability))
        result[metric] = {
            "mean_across_seeds": float(np.mean(point_values)),
            "seed_sd": float(np.std(point_values, ddof=1)),
            "image_bootstrap_ci95": [
                float(np.quantile(array, 0.025)),
                float(np.quantile(array, 0.975)),
            ],
        }
    return result


def calibration_bins(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 10
) -> pd.DataFrame:
    frame = pd.DataFrame({"label": labels, "probability": probabilities})
    frame["bin"] = pd.qcut(
        frame["probability"], q=bins, labels=False, duplicates="drop"
    )
    return (
        frame.groupby("bin", observed=True)
        .agg(
            n=("label", "size"),
            mean_probability=("probability", "mean"),
            observed_fraction=("label", "mean"),
        )
        .reset_index()
    )


def standardized_mean_difference(
    reference: pd.Series, target: pd.Series
) -> float:
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    target = pd.to_numeric(target, errors="coerce").dropna()
    pooled = np.sqrt(
        ((len(reference) - 1) * reference.var(ddof=1)
         + (len(target) - 1) * target.var(ddof=1))
        / (len(reference) + len(target) - 2)
    )
    return float((target.mean() - reference.mean()) / pooled)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--iterations", type=int, default=2000)
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    root = project / "experiment" / "main" / "amendment_v2_results"
    report_root = root / "final_reporting"
    figure_root = project / "figures"
    report_root.mkdir(parents=True, exist_ok=True)
    figure_root.mkdir(parents=True, exist_ok=True)

    uncertainty: dict[str, object] = {
        "status": "post-gate descriptive reporting",
        "warning": (
            "External datasets lack patient IDs; image bootstrap may "
            "underestimate uncertainty under within-patient clustering."
        ),
        "architectures": {},
    }
    for architecture_index, architecture in enumerate(ARCHITECTURES):
        uncertainty["architectures"][architecture] = {}
        for dataset_index, dataset in enumerate(EXTERNAL_DATASETS):
            reference, matrix = load_prediction_matrix(root, architecture, dataset)
            result = paired_image_bootstrap(
                reference["label"].to_numpy(),
                matrix,
                args.iterations,
                seed=20260725 + architecture_index * 10 + dataset_index,
            )
            uncertainty["architectures"][architecture][dataset] = result
    (report_root / "external_metric_uncertainty.json").write_text(
        json.dumps(uncertainty, indent=2), encoding="utf-8"
    )

    columns = 3
    rows = int(np.ceil(len(ARCHITECTURES) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(5.2 * columns, 4.4 * rows), sharex=True, sharey=True
    )
    flat_axes = np.atleast_1d(axes).ravel()
    calibration_rows: list[pd.DataFrame] = []
    for axis, architecture in zip(flat_axes, ARCHITECTURES):
        for dataset, label, color in (
            ("internal_test", "GRAZ internal", "#2166ac"),
            ("fracatlas_known_benchmark", "FracAtlas known benchmark", "#b2182b"),
        ):
            reference, matrix = load_prediction_matrix(root, architecture, dataset)
            bins = calibration_bins(
                reference["label"].to_numpy(), matrix.mean(axis=0), bins=10
            )
            bins.insert(0, "dataset", dataset)
            bins.insert(0, "architecture", architecture)
            calibration_rows.append(bins)
            axis.plot(
                bins["mean_probability"],
                bins["observed_fraction"],
                marker="o",
                linewidth=1.8,
                label=label,
                color=color,
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
        axis.set_title(architecture.replace("_", " ").title())
        axis.set_xlabel("Mean predicted probability")
        axis.grid(alpha=0.25)
    for axis in flat_axes[len(ARCHITECTURES):]:
        axis.axis("off")
    flat_axes[0].set_ylabel("Observed fracture fraction")
    flat_axes[min(1, len(ARCHITECTURES) - 1)].legend(frameon=False, loc="upper left")
    fig.suptitle("Calibration under internal and cross-dataset evaluation")
    fig.tight_layout()
    fig.savefig(
        figure_root / "amendment_v2_calibration_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    pd.concat(calibration_rows, ignore_index=True).to_csv(
        report_root / "calibration_deciles.csv", index=False
    )

    manifest = pd.read_csv(
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv",
        low_memory=False,
    )
    graz = manifest.query(
        "analysis_role == 'development_source_graz' and split == 'internal_test'"
    ).sample(n=2000, random_state=20260725)
    domains = {
        "fracatlas_hand": manifest.query(
            "analysis_role == 'external_primary_fracatlas_hand'"
        ),
        "ortho_wrist_forearm": manifest.query(
            "analysis_role == 'external_secondary_orthofrac_wrist_forearm'"
        ),
    }
    shift_rows: list[dict[str, object]] = []
    for domain, target in domains.items():
        for variable in ("width", "height", "bytes"):
            shift_rows.append(
                {
                    "comparison": f"graz_internal_vs_{domain}",
                    "variable": variable,
                    "standardized_mean_difference_target_minus_graz": (
                        standardized_mean_difference(graz[variable], target[variable])
                    ),
                }
            )
        shift_rows.append(
            {
                "comparison": f"graz_internal_vs_{domain}",
                "variable": "aspect_ratio",
                "standardized_mean_difference_target_minus_graz": (
                    standardized_mean_difference(
                        graz["width"] / graz["height"],
                        target["width"] / target["height"],
                    )
                ),
            }
        )
    pd.DataFrame(shift_rows).to_csv(
        report_root / "observable_shift_effect_sizes.csv", index=False
    )
    print(json.dumps(uncertainty, indent=2))


if __name__ == "__main__":
    main()
