from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps


ROOT = Path(".")
SPLITS = ROOT / "data" / "metadata" / "splits"
RUN = ROOT / "experiment" / "main" / "amendment_v2_results" / "runs" / "convnext_tiny_seed20260725"
OUT = ROOT / "manuscript" / "image_panels"
OUT.mkdir(parents=True, exist_ok=True)


def load_for_display(path: str | Path) -> Image.Image:
    img = Image.open(path)
    if img.mode in ("I;16", "I", "F"):
        arr = np.asarray(img).astype("float32")
        lo, hi = np.percentile(arr, [1, 99])
        if hi <= lo:
            lo, hi = float(arr.min()), float(arr.max())
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
        img = Image.fromarray((arr * 255).astype("uint8"), mode="L")
    else:
        img = ImageOps.grayscale(img)
        img = ImageOps.autocontrast(img)
    return img


def choose_representative() -> pd.DataFrame:
    sources = [
        ("GRAZPEDWRI-DX", SPLITS / "graz_development_v1.csv", "GRAZ pediatric wrist"),
        ("FracAtlas", SPLITS / "fracatlas_hand_external_v1.csv", "FracAtlas hand benchmark"),
        ("OrthoFrac-XR", SPLITS / "orthofrac_wrist_forearm_external_v1.csv", "OrthoFrac-XR wrist/forearm"),
    ]
    rows = []
    for dataset, csv_path, label in sources:
        df = pd.read_csv(csv_path)
        df = df[(df["readable"] == True) | (df["readable"].astype(str).str.lower() == "true")]
        for target, name in [(1.0, "fracture-positive"), (0.0, "fracture-negative")]:
            sub = df[df["binary_label_candidate"].astype(float) == target].copy()
            if dataset == "GRAZPEDWRI-DX" and "split" in sub.columns:
                preferred = sub[sub["split"] == "internal_test"]
                if len(preferred):
                    sub = preferred
            # Choose a deterministic mid-sized image rather than the first file.
            sub["area"] = pd.to_numeric(sub["width"], errors="coerce") * pd.to_numeric(sub["height"], errors="coerce")
            sub = sub.sort_values(["area", "image_id"], ascending=[False, True])
            idx = min(10, len(sub) - 1)
            r = sub.iloc[idx]
            rows.append(
                {
                    "dataset": dataset,
                    "display_dataset": label,
                    "case_type": name,
                    "image_id": r["image_id"],
                    "path": r["path"],
                    "label": int(target),
                    "anatomy": r.get("anatomy", ""),
                    "width": r.get("width", ""),
                    "height": r.get("height", ""),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "figure2_representative_cases.csv", index=False)
    return out


def plot_representative(cases: pd.DataFrame) -> None:
    datasets = ["GRAZPEDWRI-DX", "FracAtlas", "OrthoFrac-XR"]
    case_types = ["fracture-positive", "fracture-negative"]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.0), dpi=300)
    for r_i, case_type in enumerate(case_types):
        for c_i, dataset in enumerate(datasets):
            ax = axes[r_i, c_i]
            row = cases[(cases["dataset"] == dataset) & (cases["case_type"] == case_type)].iloc[0]
            img = load_for_display(row["path"])
            ax.imshow(img, cmap="gray")
            ax.set_axis_off()
            title = row["display_dataset"] if r_i == 0 else ""
            subtitle = f"{case_type}\n{row['image_id']}"
            ax.set_title((title + "\n" if title else "") + subtitle, fontsize=9)
    fig.suptitle("Representative public radiographs across datasets", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "figure2_representative_public_radiographs.png", bbox_inches="tight")
    plt.close(fig)


def threshold() -> float:
    with (RUN / "metrics.json").open(encoding="utf-8") as f:
        metrics = json.load(f)
    return float(metrics["validation"]["classification_threshold"])


def choose_high_conf_errors() -> pd.DataFrame:
    th = threshold()
    pred_files = [
        ("FracAtlas", RUN / "predictions_fracatlas_known_benchmark.csv"),
        ("OrthoFrac-XR", RUN / "predictions_ortho_secondary.csv"),
    ]
    rows = []
    for dataset, pred_path in pred_files:
        df = pd.read_csv(pred_path)
        df["label"] = df["label"].astype(float)
        df["probability"] = df["probability"].astype(float)
        df["pred"] = (df["probability"] >= th).astype(int)
        df["correct"] = df["pred"] == df["label"].astype(int)
        df["error_type"] = ""
        df.loc[(df["label"] == 0) & (df["pred"] == 1), "error_type"] = "false-positive"
        df.loc[(df["label"] == 1) & (df["pred"] == 0), "error_type"] = "false-negative"
        df["confidence_against_truth"] = 0.0
        df.loc[df["error_type"] == "false-positive", "confidence_against_truth"] = df["probability"]
        df.loc[df["error_type"] == "false-negative", "confidence_against_truth"] = 1.0 - df["probability"]
        err = df[~df["correct"]].copy()
        for error_type in ["false-positive", "false-negative"]:
            sub = err[err["error_type"] == error_type].sort_values(
                ["confidence_against_truth", "image_id"], ascending=[False, True]
            )
            if len(sub):
                r = sub.iloc[0]
                rows.append(
                    {
                        "dataset": dataset,
                        "error_type": error_type,
                        "image_id": r["image_id"],
                        "path": r["path"],
                        "label": int(r["label"]),
                        "pred": int(r["pred"]),
                        "probability": float(r["probability"]),
                        "classification_threshold": th,
                        "confidence_against_truth": float(r["confidence_against_truth"]),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "figure5_high_confidence_error_cases.csv", index=False)
    return out


def plot_errors(cases: pd.DataFrame) -> None:
    n = len(cases)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.2), dpi=300)
    if n == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, cases.iterrows()):
        img = load_for_display(row["path"])
        ax.imshow(img, cmap="gray")
        ax.set_axis_off()
        title = (
            f"{row['dataset']}\n{row['error_type']}\n"
            f"label={row['label']}, pred={row['pred']}, p={row['probability']:.3f}"
        )
        ax.set_title(title, fontsize=9)
    fig.suptitle("High-confidence external errors at the validation-derived threshold", fontsize=13, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT / "figure5_high_confidence_external_errors.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    reps = choose_representative()
    plot_representative(reps)
    errs = choose_high_conf_errors()
    plot_errors(errs)
    print(f"Wrote outputs to {OUT}")
    print(reps.to_string(index=False))
    print(errs.to_string(index=False))


if __name__ == "__main__":
    main()
