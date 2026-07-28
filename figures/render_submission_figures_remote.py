from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd


ROOT = Path(".")
RESULTS = ROOT / "experiment" / "main" / "amendment_v2_results"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


DATASET_LABELS = {
    "internal_test": "GRAZ\ninternal test",
    "fracatlas_known_benchmark": "FracAtlas\nhand benchmark",
    "ortho_secondary": "OrthoFrac-XR\nsecondary check",
}

ARCH_LABELS = {"resnet18": "ResNet18", "convnext_tiny": "ConvNeXt-Tiny"}
ARCH_COLORS = {"resnet18": "#2563eb", "convnext_tiny": "#dc2626"}


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure1() -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.96, "Study design and evidence boundary", ha="center", va="top", fontsize=16, weight="bold")
    ax.text(
        0.5,
        0.91,
        "Only GRAZPEDWRI-DX was used for model, threshold, and confidence-rule selection",
        ha="center",
        va="top",
        fontsize=10.5,
    )
    boxes = [
        (0.06, 0.56, 0.22, 0.22, "GRAZPEDWRI-DX", "Pediatric wrist radiographs\npatient-level split\ndevelopment source"),
        (0.39, 0.67, 0.22, 0.16, "Training + validation", "ResNet18 and ConvNeXt-Tiny\n5 fixed seeds"),
        (0.39, 0.42, 0.22, 0.16, "Internal test", "Frozen evaluation\nGRAZ held-out patients"),
        (0.72, 0.65, 0.23, 0.19, "FracAtlas", "Hand radiographs\ndomain-shifted benchmark\nnot pediatric-wrist matched"),
        (0.72, 0.38, 0.23, 0.19, "OrthoFrac-XR", "Wrist/forearm subset\nlimited secondary check\nimage-level uncertainty"),
    ]
    for x, y, w, h, title, desc in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.5,
            edgecolor="#4f46e5",
            facecolor="#eef2ff",
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.045, title, ha="center", va="top", fontsize=11, weight="bold")
        ax.text(x + w / 2, y + h - 0.095, desc, ha="center", va="top", fontsize=9)

    arrow_kw = dict(arrowstyle="-|>", color="#334155", lw=1.7, shrinkA=2, shrinkB=2)
    ax.annotate("", xy=(0.39, 0.75), xytext=(0.28, 0.67), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.50, 0.58), xytext=(0.50, 0.67), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.72, 0.74), xytext=(0.61, 0.75), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.72, 0.48), xytext=(0.61, 0.50), arrowprops=arrow_kw)

    rect = patches.FancyBboxPatch(
        (0.16, 0.14),
        0.68,
        0.13,
        boxstyle="round,pad=0.014,rounding_size=0.02",
        linewidth=1.5,
        edgecolor="#f97316",
        facecolor="#fff7ed",
    )
    ax.add_patch(rect)
    ax.text(0.5, 0.225, "Evidence boundary", ha="center", va="center", fontsize=11, weight="bold")
    ax.text(
        0.5,
        0.175,
        "Cross-dataset reliability audit; no clinical deployment claim and no pediatric radiologist reader comparison",
        ha="center",
        va="center",
        fontsize=9.5,
    )
    save(fig, "figure1_study_design")


def read_aggregate() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "aggregate_metrics.csv")
    return df[df["dataset"].isin(DATASET_LABELS.keys())].copy()


def figure3_auroc() -> None:
    df = read_aggregate()
    datasets = ["internal_test", "fracatlas_known_benchmark", "ortho_secondary"]
    archs = ["resnet18", "convnext_tiny"]
    x = range(len(datasets))
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    width = 0.34
    for i, arch in enumerate(archs):
        sub = df[df["architecture"] == arch].set_index("dataset").loc[datasets]
        xpos = [v + (i - 0.5) * width for v in x]
        ax.bar(
            xpos,
            sub["auroc_mean"],
            width=width,
            yerr=sub["auroc_std"],
            capsize=4,
            color=ARCH_COLORS[arch],
            alpha=0.9,
            label=ARCH_LABELS[arch],
        )
        for xp, val in zip(xpos, sub["auroc_mean"]):
            ax.text(xp, val + 0.035, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel("AUROC")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(list(x), [DATASET_LABELS[d] for d in datasets])
    ax.set_title("Cross-dataset discrimination", fontsize=13, weight="bold")
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "figure3_cross_dataset_auroc")


def figure3b_operating_points() -> None:
    df = read_aggregate()
    datasets = ["internal_test", "fracatlas_known_benchmark", "ortho_secondary"]
    archs = ["resnet18", "convnext_tiny"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1), sharey=True)
    width = 0.34
    metric_colors = {"Sensitivity": "#059669", "Specificity": "#7c3aed"}
    for ax, arch in zip(axes, archs):
        sub = df[df["architecture"] == arch].set_index("dataset").loc[datasets]
        xs = range(len(datasets))
        for i, (metric, col, color) in enumerate(
            [("Sensitivity", "sensitivity_mean", metric_colors["Sensitivity"]), ("Specificity", "specificity_mean", metric_colors["Specificity"])]
        ):
            xpos = [v + (i - 0.5) * width for v in xs]
            ax.bar(xpos, sub[col], width=width, color=color, alpha=0.88, label=metric)
            for xp, val in zip(xpos, sub[col]):
                ax.text(xp, val + 0.025, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(ARCH_LABELS[arch], fontsize=12, weight="bold")
        ax.set_xticks(list(xs), [DATASET_LABELS[d] for d in datasets])
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e5e7eb", linewidth=0.8)
    axes[0].set_ylabel("Metric value at validation-derived threshold")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle("Validation-derived operating points under dataset shift", fontsize=13, weight="bold")
    save(fig, "figure3b_operating_points")


def main() -> None:
    figure1()
    figure3_auroc()
    figure3b_operating_points()
    print("submission-safe figures written:")
    for p in sorted(OUT.glob("figure1_study_design.*")) + sorted(OUT.glob("figure3_cross_dataset_auroc.*")) + sorted(
        OUT.glob("figure3b_operating_points.*")
    ):
        print(p, p.stat().st_size)


if __name__ == "__main__":
    main()
