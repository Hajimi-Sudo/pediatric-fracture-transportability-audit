#!/usr/bin/env python3
"""Second-stage quantitative triage for perceptual-hash duplicate candidates.

This script never excludes an image automatically. It creates a reproducible
manual-review queue using independent pixel-similarity evidence.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


@lru_cache(maxsize=2048)
def load_normalized(path_text: str) -> tuple[np.ndarray, float]:
    with Image.open(path_text) as image:
        width, height = image.size
        aspect_ratio = width / height
        gray = image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
        array = np.asarray(gray, dtype=np.float32)
    low, high = np.percentile(array, [1, 99])
    if high <= low:
        normalized = np.zeros_like(array)
    else:
        normalized = np.clip((array - low) / (high - low), 0.0, 1.0)
    return normalized, aspect_ratio


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    left_flat = left.ravel() - float(left.mean())
    right_flat = right.ravel() - float(right.mean())
    denominator = float(
        np.sqrt(np.dot(left_flat, left_flat) * np.dot(right_flat, right_flat))
    )
    if denominator == 0:
        return 0.0
    return float(np.dot(left_flat, right_flat) / denominator)


def inspect_pair(row: pd.Series) -> dict[str, object]:
    left, left_aspect = load_normalized(str(row["path_a"]))
    right, right_aspect = load_normalized(str(row["path_b"]))
    corr_direct = correlation(left, right)
    corr_hflip = correlation(left, np.fliplr(right))
    best_corr = max(corr_direct, corr_hflip)
    best_orientation = "direct" if corr_direct >= corr_hflip else "horizontal_flip"
    aspect_delta = abs(left_aspect - right_aspect) / max(left_aspect, right_aspect)
    mae_direct = float(np.mean(np.abs(left - right)))
    mae_hflip = float(np.mean(np.abs(left - np.fliplr(right))))
    best_mae = min(mae_direct, mae_hflip)

    if best_corr >= 0.995 and aspect_delta <= 0.02:
        tier = "A_manual_review_priority"
    elif best_corr >= 0.98 and aspect_delta <= 0.05:
        tier = "B_manual_review"
    else:
        tier = "C_low_similarity_hash_collision"

    result = row.to_dict()
    result.update(
        {
            "pixel_corr_direct": corr_direct,
            "pixel_corr_horizontal_flip": corr_hflip,
            "best_pixel_corr": best_corr,
            "best_orientation": best_orientation,
            "best_normalized_mae": best_mae,
            "relative_aspect_ratio_delta": aspect_delta,
            "triage_tier": tier,
            "automatic_exclusion": False,
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    args = parser.parse_args()

    project = Path(args.project_root)
    audit = project / "data" / "metadata" / "audit"
    output = project / "data" / "metadata" / "near_duplicate_review"
    output.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(audit / "perceptual_duplicate_pairs.csv")
    candidates = candidates[candidates["cross_dataset"]].copy()
    results = pd.DataFrame(
        inspect_pair(row) for _, row in candidates.iterrows()
    ).sort_values(
        ["triage_tier", "best_pixel_corr", "distance"],
        ascending=[True, False, True],
    )
    results.to_csv(output / "near_duplicate_adjudication_v1.csv", index=False)
    manual = results[
        results["triage_tier"].isin(
            ["A_manual_review_priority", "B_manual_review"]
        )
    ]
    manual.to_csv(output / "manual_review_queue_v1.csv", index=False)

    summary = {
        "cross_dataset_candidates": int(len(results)),
        "triage_counts": {
            str(key): int(value)
            for key, value in results["triage_tier"].value_counts().items()
        },
        "manual_review_queue": int(len(manual)),
        "automatic_exclusions": 0,
        "rule": {
            "A_manual_review_priority": (
                "best pixel correlation >=0.995 and relative aspect ratio "
                "difference <=0.02"
            ),
            "B_manual_review": (
                "best pixel correlation >=0.98 and relative aspect ratio "
                "difference <=0.05"
            ),
            "C_low_similarity_hash_collision": "all remaining dHash candidates",
        },
    }
    (output / "near_duplicate_review_summary_v1.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
