#!/usr/bin/env python3
"""Generate manuscript-ready figures after Amendment v2B completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_LABELS = {
    "internal_test": "GRAZ internal",
    "fracatlas_known_benchmark": "FracAtlas",
    "ortho_secondary": "Ortho",
}
ARCH_LABELS = {
    "resnet18": "ResNet18",
    "convnext_tiny": "ConvNeXt-T",
    "densenet121": "DenseNet121",
    "efficientnet_b0": "EffNet-B0",
    "swin_tiny": "Swin-T",
}
ARCH_ORDER = list(ARCH_LABELS)
DATASET_ORDER = ["internal_test", "fracatlas_known_benchmark", "ortho_secondary"]


def require_complete(root: Path) -> None:
    status_path = root / "aggregate_status.json"
    if not status_path.exists():
        raise RuntimeError("Run aggregate_amendment_v2.py before plotting.")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("missing_runs"):
        raise RuntimeError(f"Cannot plot incomplete results: {status['missing_runs']}")


def plot_workflow(project: Path, figure_root: Path) -> None:
    boxes = [
        ("Public data audit", "GRAZPEDWRI-DX\nFracAtlas hand\nOrtho wrist/forearm"),
        ("Frozen protocol", "Patient-level GRAZ split\nManifest SHA-256 locked"),
        ("Model training", "5 backbones x 5 seeds\nGRAZ validation selection only"),
        ("Evaluation", "Internal test\nKnown FracAtlas benchmark\nLimited Ortho replication"),
        ("Audit outputs", "AUROC/AUPRC/Brier/ECE\nCalibration\nDomain shift\nConfidence transfer"),
    ]
    fig, axis = plt.subplots(figsize=(13.5, 3.1))
    axis.axis("off")
    x_positions = np.linspace(0.06, 0.94, len(boxes))
    for index, (title, body) in enumerate(boxes):
        x = x_positions[index]
        axis.text(
            x,
            0.62,
            title + "\n" + body,
            ha="center",
            va="center",
            fontsize=9.2,
            bbox={
                "boxstyle": "round,pad=0.45,rounding_size=0.06",
                "facecolor": "#f7f7f7",
                "edgecolor": "#4c4c4c",
                "linewidth": 1.0,
            },
        )
        if index < len(boxes) - 1:
            axis.annotate(
                "",
                xy=(x_positions[index + 1] - 0.07, 0.62),
                xytext=(x + 0.07, 0.62),
                arrowprops={"arrowstyle": "->", "linewidth": 1.2, "color": "#333333"},
            )
    axis.set_title("Leakage-audited public radiograph generalizability study", pad=12)
    fig.tight_layout()
    fig.savefig(figure_root / "amendment_v2b_workflow.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_auroc(root: Path, figure_root: Path) -> None:
    aggregate = pd.read_csv(root / "aggregate_metrics.csv")
    aggregate = aggregate[aggregate["dataset"].isin(DATASET_ORDER)].copy()
    aggregate["architecture"] = pd.Categorical(
        aggregate["architecture"], categories=ARCH_ORDER, ordered=True
    )
    aggregate["dataset"] = pd.Categorical(
        aggregate["dataset"], categories=DATASET_ORDER, ordered=True
    )
    aggregate = aggregate.sort_values(["dataset", "architecture"])

    fig, axis = plt.subplots(figsize=(10.8, 5.4))
    offsets = np.linspace(-0.28, 0.28, len(ARCH_ORDER))
    colors = {
        "resnet18": "#4c78a8",
        "convnext_tiny": "#f58518",
        "densenet121": "#54a24b",
        "efficientnet_b0": "#b279a2",
        "swin_tiny": "#e45756",
    }
    for arch_index, architecture in enumerate(ARCH_ORDER):
        subset = aggregate[aggregate["architecture"] == architecture]
        if subset.empty:
            continue
        x = np.arange(len(DATASET_ORDER)) + offsets[arch_index]
        axis.errorbar(
            x,
            subset["auroc_mean"],
            yerr=subset["auroc_std"],
            fmt="o",
            capsize=3,
            linewidth=1.4,
            markersize=5,
            label=ARCH_LABELS[architecture],
            color=colors[architecture],
        )
    axis.axhline(0.65, color="#6b6b6b", linestyle="--", linewidth=1.0)
    axis.text(2.35, 0.655, "0.65 stop line", fontsize=8.5, color="#555555")
    axis.set_xticks(np.arange(len(DATASET_ORDER)))
    axis.set_xticklabels([DATASET_LABELS[name] for name in DATASET_ORDER])
    axis.set_ylabel("AUROC, mean +/- seed SD")
    axis.set_ylim(0.45, 1.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=3, loc="lower left")
    axis.set_title("Internal validation remains high while cross-dataset performance varies")
    fig.tight_layout()
    fig.savefig(figure_root / "amendment_v2b_auroc_by_dataset.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_domain_shift(root: Path, figure_root: Path) -> None:
    metrics = json.loads(
        (root / "domain_shift" / "domain_shift_metrics.json").read_text(
            encoding="utf-8"
        )
    )
    shift = pd.read_csv(root / "final_reporting" / "observable_shift_effect_sizes.csv")
    shift["comparison"] = shift["comparison"].str.replace(
        "graz_internal_vs_", "", regex=False
    )
    label_map = {
        "fracatlas_hand": "FracAtlas",
        "ortho_wrist_forearm": "Ortho",
    }
    shift["target"] = shift["comparison"].map(label_map)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    pivot = shift.pivot(index="variable", columns="target", values="standardized_mean_difference_target_minus_graz")
    pivot = pivot.loc[["width", "height", "bytes", "aspect_ratio"]]
    pivot.plot(kind="bar", ax=axes[0], color=["#b2182b", "#2166ac"])
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_ylabel("Standardized mean difference\n(target minus GRAZ)")
    axes[0].set_xlabel("")
    axes[0].set_title("Observable source differences")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    domain_rows = []
    for comparison, values in metrics["comparisons"].items():
        target = "FracAtlas" if "fracatlas" in comparison else "Ortho"
        domain_rows.append(
            {
                "target": target,
                "domain_classifier_auroc": values["domain_classifier_auroc"],
                "linear_mmd2": values["linear_mmd2"],
            }
        )
    domain = pd.DataFrame(domain_rows)
    axes[1].bar(
        domain["target"],
        domain["domain_classifier_auroc"],
        color=["#b2182b", "#2166ac"],
        width=0.55,
    )
    for _, row in domain.iterrows():
        axes[1].text(
            row["target"],
            row["domain_classifier_auroc"] - 0.04,
            f"MMD2 {row['linear_mmd2']:.1f}",
            ha="center",
            va="top",
            color="white",
            fontsize=9,
        )
    axes[1].set_ylim(0.90, 1.005)
    axes[1].set_ylabel("Dataset-source classifier AUROC")
    axes[1].set_title("Label-free dataset separability")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_root / "amendment_v2b_domain_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()

    project = Path(args.project_root).resolve()
    root = project / "experiment" / "main" / "amendment_v2_results"
    figure_root = project / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    require_complete(root)
    plot_workflow(project, figure_root)
    plot_auroc(root, figure_root)
    plot_domain_shift(root, figure_root)
    print(
        json.dumps(
            {
                "figures": [
                    "amendment_v2b_workflow.png",
                    "amendment_v2b_auroc_by_dataset.png",
                    "amendment_v2b_domain_shift.png",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
