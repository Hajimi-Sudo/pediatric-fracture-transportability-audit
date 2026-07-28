#!/usr/bin/env python3
"""Shared utilities for the frozen JOSR fracture Pilot."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import Dataset


MANIFEST_SHA256 = (
    "8d9a327348425ae432b7967232e9ceea40dcf70ef6cfa50f587523a79688f745"
)
SEED = 20260725


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(path: Path) -> pd.DataFrame:
    observed = sha256_file(path)
    if observed != MANIFEST_SHA256:
        raise RuntimeError(
            f"Frozen manifest hash mismatch: {observed} != {MANIFEST_SHA256}"
        )
    frame = pd.read_csv(path, low_memory=False)
    included = frame[frame["exclusion_reason"].fillna("").eq("")].copy()
    if included.groupby("sha256").size().max() != 1:
        raise RuntimeError("Exact duplicate leakage remains in included rows.")
    graz = included[included["dataset"].eq("GRAZPEDWRI-DX")]
    if graz.groupby("patient_id")["split"].nunique().max() != 1:
        raise RuntimeError("A GRAZ patient crosses frozen splits.")
    external = included[~included["dataset"].eq("GRAZPEDWRI-DX")]
    if not external["split"].eq("external_test_locked").all():
        raise RuntimeError("An external image is not locked.")
    if included["binary_label_candidate"].isna().any():
        raise RuntimeError("An included label is ambiguous.")
    return included


def image_to_uint8_grayscale(path: str) -> Image.Image:
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 3:
        array = (
            0.299 * array[..., 0]
            + 0.587 * array[..., 1]
            + 0.114 * array[..., 2]
        )
    array = np.asarray(array, dtype=np.float32)
    finite = np.isfinite(array)
    if not finite.any():
        raise ValueError(f"Image has no finite pixels: {path}")
    low, high = np.percentile(array[finite], [0.5, 99.5])
    if high <= low:
        scaled = np.zeros(array.shape, dtype=np.uint8)
    else:
        scaled = np.clip((array - low) / (high - low), 0.0, 1.0)
        scaled = np.round(scaled * 255.0).astype(np.uint8)
    return Image.fromarray(scaled, mode="L")


class FractureDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform):
        self.frame = frame.reset_index(drop=True).copy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = image_to_uint8_grayscale(str(row["path"]))
        image = self.transform(image)
        label = torch.tensor(
            float(row["binary_label_candidate"]), dtype=torch.float32
        )
        return image, label, index


def expected_calibration_error(
    y_true: np.ndarray, probability: np.ndarray, bins: int = 15
) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            selected = (probability >= lower) & (probability <= upper)
        else:
            selected = (probability >= lower) & (probability < upper)
        if not selected.any():
            continue
        accuracy = float(np.mean(y_true[selected]))
        confidence = float(np.mean(probability[selected]))
        value += float(selected.mean()) * abs(accuracy - confidence)
    return value


def calibration_intercept_slope(
    y_true: np.ndarray, probability: np.ndarray
) -> tuple[float, float]:
    import statsmodels.api as sm

    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    logit = np.log(clipped / (1.0 - clipped))
    design = sm.add_constant(logit)
    try:
        fit = sm.GLM(y_true, design, family=sm.families.Binomial()).fit()
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return math.nan, math.nan


def choose_youden_threshold(
    y_true: np.ndarray, probability: np.ndarray
) -> float:
    false_positive, true_positive, thresholds = roc_curve(y_true, probability)
    finite = np.isfinite(thresholds)
    scores = true_positive[finite] - false_positive[finite]
    return float(thresholds[finite][int(np.argmax(scores))])


def binary_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    classification_threshold: float,
) -> dict[str, float]:
    prediction = probability >= classification_threshold
    positive = y_true == 1
    negative = ~positive
    sensitivity = float(np.mean(prediction[positive])) if positive.any() else math.nan
    specificity = (
        float(np.mean(~prediction[negative])) if negative.any() else math.nan
    )
    intercept, slope = calibration_intercept_slope(y_true, probability)
    return {
        "n": int(len(y_true)),
        "positives": int(positive.sum()),
        "negatives": int(negative.sum()),
        "auroc": float(roc_auc_score(y_true, probability)),
        "auprc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "ece_15": expected_calibration_error(y_true, probability, bins=15),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "classification_threshold": float(classification_threshold),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "error_rate": float(np.mean(prediction != y_true)),
    }


def bootstrap_auroc(
    frame: pd.DataFrame,
    group_column: str | None,
    iterations: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    if group_column:
        groups = frame[group_column].astype(str).unique()
        rows_by_group = {
            group: frame.index[frame[group_column].astype(str).eq(group)].to_numpy()
            for group in groups
        }
        for _ in range(iterations):
            sampled_groups = rng.choice(groups, size=len(groups), replace=True)
            sampled_indices = np.concatenate(
                [rows_by_group[group] for group in sampled_groups]
            )
            sample = frame.loc[sampled_indices]
            if sample["label"].nunique() < 2:
                continue
            values.append(roc_auc_score(sample["label"], sample["probability"]))
    else:
        indices = frame.index.to_numpy()
        for _ in range(iterations):
            sampled_indices = rng.choice(indices, size=len(indices), replace=True)
            sample = frame.loc[sampled_indices]
            if sample["label"].nunique() < 2:
                continue
            values.append(roc_auc_score(sample["label"], sample["probability"]))
    array = np.asarray(values, dtype=float)
    return {
        "iterations_requested": iterations,
        "iterations_valid": int(len(array)),
        "median": float(np.median(array)),
        "ci95": [
            float(np.quantile(array, 0.025)),
            float(np.quantile(array, 0.975)),
        ],
    }


def atomic_json_dump(data: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_environment(path: Path) -> None:
    import PIL
    import sklearn
    import torchvision

    lines = [
        f"python={os.sys.version.replace(os.linesep, ' ')}",
        f"torch={torch.__version__}",
        f"torchvision={torchvision.__version__}",
        f"numpy={np.__version__}",
        f"pandas={pd.__version__}",
        f"sklearn={sklearn.__version__}",
        f"pillow={PIL.__version__}",
        f"cuda_available={torch.cuda.is_available()}",
        (
            f"gpu={torch.cuda.get_device_name(0)}"
            if torch.cuda.is_available()
            else "gpu=none"
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def prediction_frame(
    source: pd.DataFrame,
    indices: Iterable[int],
    labels: Iterable[float],
    probabilities: Iterable[float],
) -> pd.DataFrame:
    selected = source.iloc[list(indices)].copy().reset_index(drop=True)
    multiscan = selected.get(
        "multiscan", pd.Series(pd.NA, index=selected.index)
    )
    multiscan = pd.array(multiscan, dtype="Int64")
    return pd.DataFrame(
        {
            "dataset": selected["dataset"],
            "image_id": selected["image_id"],
            "path": selected["path"],
            "patient_id": selected["patient_id"],
            "study_id": selected["study_id"],
            "analysis_role": selected["analysis_role"],
            "split": selected["split"],
            "multiscan": multiscan,
            "label": list(labels),
            "probability": list(probabilities),
        }
    )
