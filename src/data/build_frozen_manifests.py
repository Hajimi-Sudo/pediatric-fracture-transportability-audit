#!/usr/bin/env python3
"""Build deterministic, leakage-aware manifests from the completed CPU audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SEED = "JOSR-20260725-v1"
GRAZ_SPLIT_FRACTIONS = {
    "train": 0.70,
    "validation": 0.10,
    "internal_test": 0.20,
}
ORTHO_WRIST_FOREARM = {"carpal", "radius", "ulna", "metacarpal"}


def stable_key(value: str) -> str:
    return hashlib.sha256(f"{SEED}|{value}".encode("utf-8")).hexdigest()


def normalize_patient_id(value: object) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return str(value)


def assign_graz_patient_splits(frame: pd.DataFrame) -> dict[str, str]:
    patients = (
        frame.groupby("patient_id", as_index=False)["binary_label_candidate"]
        .max()
        .rename(columns={"binary_label_candidate": "patient_positive"})
    )
    assignments: dict[str, str] = {}
    for stratum, group in patients.groupby("patient_positive"):
        patient_ids = sorted(
            (normalize_patient_id(value) for value in group["patient_id"]),
            key=stable_key,
        )
        count = len(patient_ids)
        train_end = round(count * GRAZ_SPLIT_FRACTIONS["train"])
        validation_end = train_end + round(
            count * GRAZ_SPLIT_FRACTIONS["validation"]
        )
        for patient_id in patient_ids[:train_end]:
            assignments[patient_id] = "train"
        for patient_id in patient_ids[train_end:validation_end]:
            assignments[patient_id] = "validation"
        for patient_id in patient_ids[validation_end:]:
            assignments[patient_id] = "internal_test"
    return assignments


def add_source_metadata(project: Path, manifest: pd.DataFrame) -> pd.DataFrame:
    raw = project / "data" / "raw"
    extracted = project / "data" / "extracted"

    graz = pd.read_csv(
        raw / "GRAZPEDWRI-DX" / "dataset.csv", encoding="utf-8-sig"
    )
    graz["image_id"] = graz["filestem"].astype(str)
    graz_keep = [
        "image_id",
        "projection",
        "initial_exam",
        "ao_classification",
        "cast",
        "diagnosis_uncertain",
        "osteopenia",
        "fracture_visible",
        "metal",
        "pixel_spacing",
        "device_manufacturer",
    ]

    frac = pd.read_csv(
        extracted / "FracAtlas" / "FracAtlas" / "dataset.csv"
    )
    frac["image_id"] = frac["image_id"].astype(str)
    frac_keep = [
        "image_id",
        "hand",
        "leg",
        "hip",
        "shoulder",
        "mixed",
        "hardware",
        "multiscan",
        "fractured",
        "fracture_count",
        "frontal",
        "lateral",
        "oblique",
    ]

    ortho = pd.read_csv(
        extracted
        / "OrthoFrac-XR"
        / "OrthoFrac-XR"
        / "Bone_metadata.csv"
    )
    ortho["image_id"] = ortho["id"].astype(str)
    ortho_keep = [
        "image_id",
        "bone_type",
        "left_right",
        "bone_width",
        "fracture_gap",
        "gap_visibility",
        "fracture_type",
        "primary_observation",
    ]

    metadata_frames = []
    for dataset, source, columns in (
        ("GRAZPEDWRI-DX", graz, graz_keep),
        ("FracAtlas", frac, frac_keep),
        ("OrthoFrac-XR", ortho, ortho_keep),
    ):
        subset = source[columns].copy()
        subset.insert(0, "dataset", dataset)
        metadata_frames.append(subset)
    metadata = pd.concat(metadata_frames, ignore_index=True, sort=False)
    return manifest.merge(
        metadata,
        on=["dataset", "image_id"],
        how="left",
        validate="many_to_one",
    )


def choose_exact_duplicate_canonical(group: pd.DataFrame) -> int:
    if group["dataset"].nunique() > 1 and "FracAtlas" in set(group["dataset"]):
        candidates = group[group["dataset"] == "FracAtlas"]
    else:
        candidates = group

    if candidates["dataset"].eq("FracAtlas").all():
        positive = candidates["binary_label_candidate"].eq(1)
        matching = candidates[
            (positive & candidates["category"].eq("Fractured"))
            | (~positive & candidates["category"].eq("Non_fractured"))
        ]
        if not matching.empty:
            candidates = matching
    return candidates.sort_values("path").index[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    args = parser.parse_args()

    project = Path(args.project_root)
    audit = project / "data" / "metadata" / "audit"
    output = project / "data" / "metadata" / "splits"
    output.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(audit / "image_inventory.csv")
    manifest["patient_id"] = manifest["patient_id"].astype("object")
    manifest["exclusion_reason"] = ""
    manifest["exact_duplicate_group"] = ""
    manifest["confirmed_near_duplicate_group"] = ""
    manifest["analysis_role"] = ""
    manifest["split"] = ""
    manifest["split_seed"] = SEED

    manifest.loc[~manifest["readable"], "exclusion_reason"] = (
        "strict_decode_failure_source_truncated"
    )
    ambiguous = (manifest["dataset"] == "OrthoFrac-XR") & manifest[
        "binary_label_candidate"
    ].isna()
    manifest.loc[ambiguous, "exclusion_reason"] = (
        "post_fracture_ambiguous_for_acute_endpoint"
    )

    duplicate_groups = 0
    for digest, group in manifest[manifest["sha256"].notna()].groupby("sha256"):
        if len(group) < 2:
            continue
        duplicate_groups += 1
        group_name = f"exact_{digest[:16]}"
        manifest.loc[group.index, "exact_duplicate_group"] = group_name
        canonical_index = choose_exact_duplicate_canonical(group)
        for index in group.index:
            if index == canonical_index:
                continue
            existing = manifest.at[index, "exclusion_reason"]
            reason = (
                "cross_dataset_exact_duplicate"
                if group["dataset"].nunique() > 1
                else "within_dataset_exact_duplicate"
            )
            manifest.at[index, "exclusion_reason"] = (
                f"{existing};{reason}".strip(";")
            )

    confirmed_near_path = (
        project
        / "data"
        / "metadata"
        / "near_duplicate_review"
        / "confirmed_near_duplicates_v1.csv"
    )
    confirmed_near_groups = 0
    if confirmed_near_path.exists():
        confirmed = pd.read_csv(confirmed_near_path)
        confirmed_near_groups = int(confirmed["group_id"].nunique())
        for _, pair in confirmed.iterrows():
            left = manifest.index[manifest["path"].eq(pair["path_a"])].tolist()
            right = manifest.index[manifest["path"].eq(pair["path_b"])].tolist()
            if len(left) != 1 or len(right) != 1:
                raise RuntimeError(
                    f"Confirmed near-duplicate paths did not resolve uniquely: "
                    f"{pair['group_id']}"
                )
            indices = left + right
            manifest.loc[
                indices, "confirmed_near_duplicate_group"
            ] = pair["group_id"]
            canonical_index = (
                left[0]
                if manifest.at[left[0], "dataset"] == "FracAtlas"
                else right[0]
            )
            for index in indices:
                if index == canonical_index:
                    continue
                existing = manifest.at[index, "exclusion_reason"]
                manifest.at[index, "exclusion_reason"] = (
                    f"{existing};confirmed_cross_dataset_near_duplicate"
                ).strip(";")

    eligible = manifest["exclusion_reason"].eq("")
    graz_mask = eligible & manifest["dataset"].eq("GRAZPEDWRI-DX")
    patient_splits = assign_graz_patient_splits(manifest[graz_mask])
    normalized_patients = manifest.loc[graz_mask, "patient_id"].map(
        normalize_patient_id
    )
    manifest.loc[graz_mask, "patient_id"] = normalized_patients
    manifest.loc[graz_mask, "analysis_role"] = "development_source_graz"
    manifest.loc[graz_mask, "split"] = normalized_patients.map(patient_splits)

    frac_mask = eligible & manifest["dataset"].eq("FracAtlas")
    frac_primary = frac_mask & manifest["anatomy"].fillna("").eq("hand")
    manifest.loc[frac_primary, "analysis_role"] = "external_primary_fracatlas_hand"
    manifest.loc[
        frac_mask & ~frac_primary, "analysis_role"
    ] = "external_stress_fracatlas_multianatomy"
    manifest.loc[frac_mask, "split"] = "external_test_locked"

    ortho_mask = eligible & manifest["dataset"].eq("OrthoFrac-XR")
    ortho_primary = ortho_mask & manifest["anatomy"].isin(ORTHO_WRIST_FOREARM)
    manifest.loc[
        ortho_primary, "analysis_role"
    ] = "external_secondary_orthofrac_wrist_forearm"
    manifest.loc[
        ortho_mask & ~ortho_primary, "analysis_role"
    ] = "external_stress_orthofrac_multianatomy"
    manifest.loc[ortho_mask, "split"] = "external_test_locked"

    excluded = manifest["exclusion_reason"].ne("")
    manifest.loc[excluded, "analysis_role"] = "excluded"
    manifest.loc[excluded, "split"] = "excluded"

    manifest = add_source_metadata(project, manifest)
    excluded = manifest["exclusion_reason"].ne("")

    included_check = manifest[~excluded]
    if included_check.groupby("sha256").size().max() != 1:
        raise RuntimeError("Exact duplicate leakage remains in included rows.")
    confirmed_included = included_check[
        included_check["confirmed_near_duplicate_group"].ne("")
    ]
    if (
        not confirmed_included.empty
        and confirmed_included.groupby("confirmed_near_duplicate_group")
        .size()
        .max()
        != 1
    ):
        raise RuntimeError(
            "A confirmed near-duplicate group has multiple included rows."
        )
    graz_check = included_check[
        included_check["dataset"].eq("GRAZPEDWRI-DX")
    ]
    if graz_check.groupby("patient_id")["split"].nunique().max() != 1:
        raise RuntimeError("A GRAZ patient appears in more than one split.")
    external_check = included_check[
        ~included_check["dataset"].eq("GRAZPEDWRI-DX")
    ]
    if not external_check["split"].eq("external_test_locked").all():
        raise RuntimeError("An external image is not locked to external test.")
    if included_check["binary_label_candidate"].isna().any():
        raise RuntimeError("An included row has an ambiguous endpoint label.")

    manifest.to_csv(output / "frozen_manifest_v1.csv", index=False)
    manifest[excluded].to_csv(output / "exclusions_v1.csv", index=False)

    role_files = {
        "graz_development_v1.csv": "development_source_graz",
        "fracatlas_hand_external_v1.csv": "external_primary_fracatlas_hand",
        "orthofrac_wrist_forearm_external_v1.csv": (
            "external_secondary_orthofrac_wrist_forearm"
        ),
        "external_stress_tests_v1.csv": (
            "external_stress_fracatlas_multianatomy",
            "external_stress_orthofrac_multianatomy",
        ),
    }
    for filename, roles in role_files.items():
        if isinstance(roles, str):
            roles = (roles,)
        manifest[manifest["analysis_role"].isin(roles)].to_csv(
            output / filename, index=False
        )

    included = manifest[manifest["exclusion_reason"].eq("")]
    summary = {
        "version": 1,
        "seed": SEED,
        "total_rows": int(len(manifest)),
        "included_rows": int(len(included)),
        "excluded_rows": int(excluded.sum()),
        "exact_duplicate_groups": duplicate_groups,
        "confirmed_near_duplicate_groups": confirmed_near_groups,
        "role_counts": {
            str(key): int(value)
            for key, value in manifest["analysis_role"].value_counts().items()
        },
        "split_counts": {
            str(key): int(value)
            for key, value in manifest["split"].value_counts().items()
        },
        "split_patient_counts": {
            split: int(
                included[
                    (included["dataset"] == "GRAZPEDWRI-DX")
                    & (included["split"] == split)
                ]["patient_id"].nunique()
            )
            for split in GRAZ_SPLIT_FRACTIONS
        },
        "role_label_counts": {
            role: {
                str(label): int(count)
                for label, count in group["binary_label_candidate"]
                .value_counts(dropna=False)
                .items()
            }
            for role, group in included.groupby("analysis_role")
        },
        "limitations": [
            "FracAtlas and OrthoFrac-XR lack patient identifiers.",
            "External confidence intervals cannot account for unknown within-patient clustering.",
            "OrthoFrac-XR wrist/forearm acute subset is a secondary analysis because n<300.",
            "Perceptual-hash candidates are screening evidence and are not automatically excluded.",
        ],
        "validation_checks": {
            "no_exact_duplicate_leakage": True,
            "confirmed_near_duplicates_quarantined": True,
            "graz_patient_disjoint_splits": True,
            "external_sets_locked": True,
            "no_ambiguous_included_labels": True,
        },
    }
    (output / "split_summary_v1.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
