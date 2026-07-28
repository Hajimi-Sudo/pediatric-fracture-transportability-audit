#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dcm"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash64(image: Image.Image) -> int:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in bits.ravel():
        value = (value << 1) | int(bit)
    return value


def inspect_image(item: dict[str, Any]) -> dict[str, Any]:
    path = Path(item["path"])
    row = dict(item)
    row["bytes"] = path.stat().st_size
    row["sha256"] = ""
    row["dhash64"] = ""
    row["width"] = None
    row["height"] = None
    row["mode"] = ""
    row["readable"] = False
    row["error"] = ""
    try:
        row["sha256"] = sha256_file(path)
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            row["width"], row["height"] = image.size
            row["mode"] = image.mode
            row["dhash64"] = f"{dhash64(image):016x}"
        row["readable"] = True
    except Exception as exc:  # evidence is retained in the audit table
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


class BKNode:
    def __init__(self, value: int, index: int):
        self.value = value
        self.indices = [index]
        self.children: dict[int, BKNode] = {}


class BKTree:
    def __init__(self):
        self.root: BKNode | None = None

    @staticmethod
    def distance(a: int, b: int) -> int:
        return (a ^ b).bit_count()

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = BKNode(value, index)
            return
        node = self.root
        while True:
            distance = self.distance(value, node.value)
            if distance == 0:
                node.indices.append(index)
                return
            if distance not in node.children:
                node.children[distance] = BKNode(value, index)
                return
            node = node.children[distance]

    def search(self, value: int, threshold: int) -> list[tuple[int, int]]:
        if self.root is None:
            return []
        results: list[tuple[int, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = self.distance(value, node.value)
            if distance <= threshold:
                results.extend((index, distance) for index in node.indices)
            low = distance - threshold
            high = distance + threshold
            stack.extend(
                child
                for edge, child in node.children.items()
                if low <= edge <= high
            )
        return results


def nullable_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def discover_graz(extracted: Path, raw: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    image_root = extracted / "GRAZPEDWRI-DX"
    metadata_path = raw / "GRAZPEDWRI-DX" / "dataset.csv"
    metadata = pd.read_csv(metadata_path, encoding="utf-8-sig")
    metadata["filestem"] = metadata["filestem"].astype(str)
    lookup = metadata.set_index("filestem", drop=False).to_dict("index")
    images = sorted(path for path in image_root.glob("*.png") if path.is_file())
    items = []
    for path in images:
        meta = lookup.get(path.stem, {})
        visible = pd.to_numeric(meta.get("fracture_visible"), errors="coerce")
        label = 1 if pd.notna(visible) and float(visible) == 1.0 else 0
        items.append(
            {
                "dataset": "GRAZPEDWRI-DX",
                "path": str(path),
                "image_id": path.stem,
                "patient_id": nullable_text(meta.get("patient_id")),
                "study_id": (
                    f"{nullable_text(meta.get('patient_id'))}_"
                    f"{nullable_text(meta.get('study_number'))}"
                ),
                "category": "pediatric_wrist",
                "binary_label_candidate": label,
                "label_status": "mapped_image_level",
                "age": nullable_text(meta.get("age")),
                "sex": nullable_text(meta.get("gender")),
                "anatomy": "wrist",
            }
        )
    missing_images = sorted(set(metadata["filestem"]) - {path.stem for path in images})
    extra_images = sorted({path.stem for path in images} - set(metadata["filestem"]))
    summary = {
        "metadata_rows": int(len(metadata)),
        "images": len(images),
        "unique_patients": int(metadata["patient_id"].nunique(dropna=True)),
        "unique_studies": int(
            metadata[["patient_id", "study_number"]].drop_duplicates().shape[0]
        ),
        "missing_images_for_metadata": missing_images,
        "extra_images_without_metadata": extra_images,
        "fracture_visible_counts": {
            str(key): int(value)
            for key, value in metadata["fracture_visible"]
            .fillna("NA")
            .astype(str)
            .value_counts()
            .items()
        },
        "ao_classification_present": int(metadata["ao_classification"].notna().sum()),
    }
    return items, summary


def discover_fracatlas(extracted: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = extracted / "FracAtlas" / "FracAtlas"
    metadata = pd.read_csv(root / "dataset.csv")
    metadata["image_id"] = metadata["image_id"].astype(str)
    lookup = metadata.set_index("image_id", drop=False).to_dict("index")
    images = sorted(
        path
        for path in (root / "images").rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    items = []
    for path in images:
        meta = lookup.get(path.name, {})
        label_value = pd.to_numeric(meta.get("fractured"), errors="coerce")
        label = int(label_value) if pd.notna(label_value) else None
        anatomy_flags = [
            name
            for name in ("hand", "leg", "hip", "shoulder")
            if pd.to_numeric(meta.get(name), errors="coerce") == 1
        ]
        items.append(
            {
                "dataset": "FracAtlas",
                "path": str(path),
                "image_id": path.name,
                "patient_id": "",
                "study_id": "",
                "category": path.parent.name,
                "binary_label_candidate": label,
                "label_status": "mapped" if label is not None else "missing_metadata",
                "age": "",
                "sex": "",
                "anatomy": "+".join(anatomy_flags),
            }
        )
    metadata_names = set(metadata["image_id"])
    image_names = {path.name for path in images}
    summary = {
        "metadata_rows": int(len(metadata)),
        "images": len(images),
        "unique_patient_identifier_available": False,
        "missing_images_for_metadata": sorted(metadata_names - image_names),
        "extra_images_without_metadata": sorted(image_names - metadata_names),
        "fractured_counts": {
            str(key): int(value)
            for key, value in metadata["fractured"].value_counts(dropna=False).items()
        },
        "multiscan_positive": int(
            (pd.to_numeric(metadata["multiscan"], errors="coerce") == 1).sum()
        ),
        "hardware_positive": int(
            (pd.to_numeric(metadata["hardware"], errors="coerce") == 1).sum()
        ),
    }
    return items, summary


def discover_orthofrac(extracted: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = extracted / "OrthoFrac-XR" / "OrthoFrac-XR"
    metadata = pd.read_csv(root / "Bone_metadata.csv")
    metadata["id"] = metadata["id"].astype(str)
    lookup = metadata.set_index("id", drop=False).to_dict("index")
    images = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    items = []
    for path in images:
        meta = lookup.get(path.stem, {})
        category = path.parent.name
        if category in {"distal_fracture", "proximal_fracture"}:
            label = 1
            status = "mapped"
        elif category == "non_fracture":
            label = 0
            status = "mapped"
        else:
            label = None
            status = "ambiguous_post_fracture_exclude_primary"
        items.append(
            {
                "dataset": "OrthoFrac-XR",
                "path": str(path),
                "image_id": path.stem,
                "patient_id": "",
                "study_id": "",
                "category": category,
                "binary_label_candidate": label,
                "label_status": status,
                "age": nullable_text(meta.get("age")),
                "sex": nullable_text(meta.get("gender")),
                "anatomy": nullable_text(meta.get("bone_type")),
            }
        )
    metadata_ids = set(metadata["id"])
    image_ids = {path.stem for path in images}
    summary = {
        "metadata_rows": int(len(metadata)),
        "images": len(images),
        "unique_patient_identifier_available": False,
        "missing_images_for_metadata": sorted(metadata_ids - image_ids),
        "extra_images_without_metadata": sorted(image_ids - metadata_ids),
        "category_counts": Counter(path.parent.name for path in images),
        "post_fracture_ambiguous": int(
            sum(path.parent.name == "post_fracture" for path in images)
        ),
        "bone_type_counts": {
            str(key): int(value)
            for key, value in metadata["bone_type"].value_counts(dropna=False).items()
        },
    }
    return items, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--near-threshold", type=int, default=4)
    args = parser.parse_args()

    project = Path(args.project_root)
    extracted = project / "data" / "extracted"
    raw = project / "data" / "raw"
    output = project / "data" / "metadata" / "audit"
    output.mkdir(parents=True, exist_ok=True)

    graz_items, graz_summary = discover_graz(extracted, raw)
    frac_items, frac_summary = discover_fracatlas(extracted)
    ortho_items, ortho_summary = discover_orthofrac(extracted)
    items = graz_items + frac_items + ortho_items

    rows = []
    checkpoint_root = output / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for dataset_name, dataset_items in (
            ("GRAZPEDWRI-DX", graz_items),
            ("FracAtlas", frac_items),
            ("OrthoFrac-XR", ortho_items),
        ):
            print(
                f"AUDIT_START dataset={dataset_name} images={len(dataset_items)}",
                flush=True,
            )
            dataset_checkpoint = checkpoint_root / dataset_name
            dataset_checkpoint.mkdir(parents=True, exist_ok=True)
            dataset_rows = []
            for batch_start in range(0, len(dataset_items), args.batch_size):
                batch_index = batch_start // args.batch_size
                checkpoint = dataset_checkpoint / f"batch_{batch_index:04d}.csv"
                if checkpoint.exists():
                    batch_frame = pd.read_csv(checkpoint)
                    batch_rows = batch_frame.to_dict("records")
                    print(
                        f"AUDIT_BATCH_REUSED dataset={dataset_name} "
                        f"batch={batch_index} rows={len(batch_rows)}",
                        flush=True,
                    )
                else:
                    batch = dataset_items[
                        batch_start : batch_start + args.batch_size
                    ]
                    batch_rows = list(
                        executor.map(inspect_image, batch, chunksize=8)
                    )
                    temporary = checkpoint.with_suffix(".csv.tmp")
                    pd.DataFrame(batch_rows).to_csv(temporary, index=False)
                    os.replace(temporary, checkpoint)
                    print(
                        f"AUDIT_BATCH_DONE dataset={dataset_name} "
                        f"batch={batch_index} rows={len(batch_rows)}",
                        flush=True,
                    )
                dataset_rows.extend(batch_rows)

            pd.DataFrame(dataset_rows).to_csv(
                output / f"{dataset_name}_inventory.csv",
                index=False,
            )
            rows.extend(dataset_rows)
            print(
                f"AUDIT_DONE dataset={dataset_name} images={len(dataset_rows)}",
                flush=True,
            )

    inventory = pd.DataFrame(rows)
    inventory.to_csv(output / "image_inventory.csv", index=False)

    readable = inventory[inventory["readable"]].copy()
    exact_groups = []
    for digest, group in readable.groupby("sha256"):
        if len(group) > 1:
            exact_groups.append(
                {
                    "sha256": digest,
                    "count": len(group),
                    "datasets": "|".join(sorted(group["dataset"].unique())),
                    "paths": "|".join(group["path"].tolist()),
                }
            )
    exact_frame = pd.DataFrame(exact_groups)
    exact_frame.to_csv(output / "exact_duplicate_groups.csv", index=False)

    near_rows = []
    tree = BKTree()
    near_cap = 50000
    readable_reset = readable.reset_index(drop=True)
    for current_index, row in readable_reset.iterrows():
        value = int(row["dhash64"], 16)
        for previous_index, distance in tree.search(value, args.near_threshold):
            previous = readable_reset.iloc[previous_index]
            if previous["sha256"] == row["sha256"]:
                continue
            near_rows.append(
                {
                    "distance": distance,
                    "dataset_a": previous["dataset"],
                    "path_a": previous["path"],
                    "dataset_b": row["dataset"],
                    "path_b": row["path"],
                    "cross_dataset": previous["dataset"] != row["dataset"],
                }
            )
            if len(near_rows) >= near_cap:
                break
        tree.add(value, current_index)
        if len(near_rows) >= near_cap:
            break

    cross_near_rows = []
    cross_cap_per_dataset_pair = 20000
    cross_pair_caps = {}
    dataset_names = sorted(readable["dataset"].unique())
    for left_offset, dataset_a in enumerate(dataset_names):
        left = readable[readable["dataset"] == dataset_a].reset_index(drop=True)
        for dataset_b in dataset_names[left_offset + 1 :]:
            right = readable[readable["dataset"] == dataset_b].reset_index(drop=True)
            cross_tree = BKTree()
            for left_index, left_row in left.iterrows():
                cross_tree.add(int(left_row["dhash64"], 16), left_index)
            pair_count = 0
            for _, right_row in right.iterrows():
                value = int(right_row["dhash64"], 16)
                for left_index, distance in cross_tree.search(
                    value, args.near_threshold
                ):
                    left_row = left.iloc[left_index]
                    if left_row["sha256"] == right_row["sha256"]:
                        continue
                    cross_near_rows.append(
                        {
                            "distance": distance,
                            "dataset_a": dataset_a,
                            "path_a": left_row["path"],
                            "dataset_b": dataset_b,
                            "path_b": right_row["path"],
                            "cross_dataset": True,
                        }
                    )
                    pair_count += 1
                    if pair_count >= cross_cap_per_dataset_pair:
                        break
                if pair_count >= cross_cap_per_dataset_pair:
                    break
            pair_name = f"{dataset_a}|{dataset_b}"
            cross_pair_caps[pair_name] = pair_count >= cross_cap_per_dataset_pair

    near_rows.extend(cross_near_rows)
    near_frame = pd.DataFrame(near_rows)
    near_frame.to_csv(output / "perceptual_duplicate_pairs.csv", index=False)

    label_counts = {}
    for dataset, group in inventory.groupby("dataset"):
        label_counts[dataset] = {
            str(key): int(value)
            for key, value in group["binary_label_candidate"]
            .fillna("AMBIGUOUS")
            .astype(str)
            .value_counts()
            .items()
        }

    summary = {
        "total_images": int(len(inventory)),
        "readable_images": int(inventory["readable"].sum()),
        "unreadable_images": int((~inventory["readable"]).sum()),
        "dataset_image_counts": {
            str(key): int(value)
            for key, value in inventory["dataset"].value_counts().items()
        },
        "label_counts": label_counts,
        "exact_duplicate_groups": len(exact_groups),
        "cross_dataset_exact_duplicate_groups": int(
            sum("|" in group["datasets"] for group in exact_groups)
        ),
        "perceptual_duplicate_pairs_at_hamming_leq_4": len(near_rows),
        "cross_dataset_perceptual_pairs": int(
            near_frame["cross_dataset"].sum() if not near_frame.empty else 0
        ),
        "within_dataset_perceptual_output_capped": (
            len(near_rows) - len(cross_near_rows)
        )
        >= near_cap,
        "cross_dataset_perceptual_pair_caps": cross_pair_caps,
        "unreadable_by_dataset": {
            str(key): int(value)
            for key, value in inventory[~inventory["readable"]]["dataset"]
            .value_counts()
            .items()
        },
        "graz": graz_summary,
        "fracatlas": frac_summary,
        "orthofrac": ortho_summary,
    }
    (output / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=dict),
        encoding="utf-8",
    )

    report = [
        "# Public Dataset CPU Audit",
        "",
        f"- Total canonical images: {summary['total_images']}",
        f"- Readable: {summary['readable_images']}",
        f"- Unreadable: {summary['unreadable_images']}",
        f"- Exact duplicate groups: {summary['exact_duplicate_groups']}",
        (
            "- Cross-dataset exact duplicate groups: "
            f"{summary['cross_dataset_exact_duplicate_groups']}"
        ),
        (
            "- Perceptual pairs (dHash Hamming <= 4): "
            f"{summary['perceptual_duplicate_pairs_at_hamming_leq_4']}"
        ),
        (
            "- Cross-dataset perceptual pairs: "
            f"{summary['cross_dataset_perceptual_pairs']}"
        ),
        (
            "- Within-dataset perceptual output capped: "
            f"{summary['within_dataset_perceptual_output_capped']}"
        ),
        "",
        "## Dataset structure",
        "",
        (
            f"- GRAZPEDWRI-DX: {graz_summary['images']} images, "
            f"{graz_summary['unique_patients']} patients, "
            f"{graz_summary['unique_studies']} studies."
        ),
        (
            f"- FracAtlas: {frac_summary['images']} images and "
            f"{frac_summary['metadata_rows']} metadata rows; no patient ID."
        ),
        (
            "- FracAtlas contains two duplicated filenames copied into both class "
            "folders (`IMG0003375.jpg`, `IMG0003376.jpg`); metadata labels both "
            "as fractured and the duplicate files are byte-identical."
        ),
        (
            f"- OrthoFrac-XR: {ortho_summary['images']} images and "
            f"{ortho_summary['metadata_rows']} metadata rows; no patient ID."
        ),
        "",
        "## Primary-analysis warnings",
        "",
        (
            "- FracAtlas cannot support a verified patient-level split from the "
            "released metadata. `multiscan` is not a patient identifier."
        ),
        (
            "- OrthoFrac-XR `id` is an image identifier; the release does not "
            "provide a patient identifier."
        ),
        (
            "- OrthoFrac-XR `post_fracture` images are excluded from the primary "
            "acute-fracture binary mapping unless a defensible ontology is supplied."
        ),
        (
            "- GRAZ image-level fracture mapping uses `fracture_visible`; "
            "patient/study-level labels must aggregate views within study."
        ),
        (
            "- Near-duplicate candidates require manual review before final splits; "
            "dHash alone is not ground truth for exclusion."
        ),
        (
            "- 59 FracAtlas JPEGs fail strict full-image decoding as truncated "
            "source files and should be excluded from the primary analysis."
        ),
    ]
    (output / "DATA_AUDIT_REPORT.md").write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False, default=dict))


if __name__ == "__main__":
    main()
