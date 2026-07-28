#!/usr/bin/env python3
"""Build a manifest for the PediURF public pediatric ulna/radius dataset.

PediURF contains fracture-positive pediatric ulna/radius radiographs grouped by
official split, fracture region, case identifier, and projection. It is therefore
used here only as a positive-case pediatric forearm stress test, not as a
binary external validation set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> dict[str, object]:
    try:
        with Image.open(path) as image:
            return {
                "readable": True,
                "width": int(image.width),
                "height": int(image.height),
                "mode": str(image.mode),
                "error": "",
            }
    except Exception as exc:  # pragma: no cover - data-dependent audit path
        return {
            "readable": False,
            "width": pd.NA,
            "height": pd.NA,
            "mode": "",
            "error": repr(exc),
        }


def build_manifest(pediurf_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for path in sorted(pediurf_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(pediurf_root)
        parts = relative.parts
        if len(parts) < 4:
            continue
        official_split, fracture_region, case_id, filename = parts[:4]
        projection = Path(filename).stem.lower()
        stat = path.stat()
        image_info = inspect_image(path)
        rows.append(
            {
                "dataset": "PediURF",
                "path": str(path),
                "image_id": str(relative).replace("/", "/"),
                "patient_id": case_id,
                "study_id": case_id,
                "official_split": official_split,
                "fracture_region": fracture_region,
                "projection": projection,
                "binary_label_candidate": 1.0,
                "label_status": "positive_only_dataset",
                "analysis_role": (
                    "external_pediurf_positive_test"
                    if official_split == "test"
                    else "external_pediurf_positive_non_test"
                ),
                "split": "external_test_locked"
                if official_split == "test"
                else "external_non_test_not_used_for_primary_analysis",
                "bytes": int(stat.st_size),
                "sha256": sha256_file(path),
                **image_info,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No PediURF images found under {pediurf_root}")
    duplicate_group = frame.groupby("sha256", sort=False).ngroup()
    duplicate_sizes = frame.groupby("sha256")["sha256"].transform("size")
    frame["exact_duplicate_group"] = [
        f"pediurf_exact_{group}" if size > 1 else ""
        for group, size in zip(duplicate_group, duplicate_sizes)
    ]
    frame["exclusion_reason"] = ""
    duplicate_noncanonical = frame.duplicated("sha256", keep="first")
    frame.loc[duplicate_noncanonical, "exclusion_reason"] = "exact_duplicate_noncanonical"
    frame.loc[duplicate_noncanonical, "analysis_role"] = "excluded_exact_duplicate"
    frame.loc[duplicate_noncanonical, "split"] = "excluded_exact_duplicate"
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pediurf-root",
        default="data/extracted/PediURF",
    )
    parser.add_argument(
        "--output",
        default="data/metadata/splits/pediurf_positive_manifest_v1.csv",
    )
    parser.add_argument(
        "--status-output",
        default="data/metadata/splits/pediurf_positive_manifest_status.json",
    )
    args = parser.parse_args()

    pediurf_root = Path(args.pediurf_root)
    if (pediurf_root / "PediURF").is_dir():
        pediurf_root = pediurf_root / "PediURF"
    frame = build_manifest(pediurf_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    summary = {
        "manifest": str(output),
        "n_images": int(len(frame)),
        "n_test_images_raw": int(frame["official_split"].eq("test").sum()),
        "n_test_images_included": int(
            (
                frame["official_split"].eq("test")
                & frame["exclusion_reason"].eq("")
                & frame["readable"].eq(True)
            ).sum()
        ),
        "n_exact_duplicate_noncanonical": int(
            frame["exclusion_reason"].eq("exact_duplicate_noncanonical").sum()
        ),
        "split_counts": frame["official_split"].value_counts().sort_index().to_dict(),
        "projection_counts": frame["projection"].value_counts().sort_index().to_dict(),
        "fracture_region_counts": frame["fracture_region"].value_counts().sort_index().to_dict(),
        "readable_counts": frame["readable"].value_counts(dropna=False).to_dict(),
        "positive_only_dataset": True,
        "primary_analysis_split": "test",
    }
    status_output = Path(args.status_output)
    status_output.parent.mkdir(parents=True, exist_ok=True)
    status_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
