#!/usr/bin/env python3
"""Label-free image and embedding shift analysis for Protocol Amendment v2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision import models, transforms

from pilot_common import FractureDataset, atomic_json_dump, verify_manifest


ROLE_NAMES = {
    "graz_internal": "development_source_graz",
    "fracatlas_hand": "external_primary_fracatlas_hand",
    "ortho_wrist_forearm": "external_secondary_orthofrac_wrist_forearm",
}


class EmbeddingModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.features = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.features(images).flatten(1)


def select_frames(manifest: pd.DataFrame, maximum: int, seed: int) -> dict[str, pd.DataFrame]:
    selected: dict[str, pd.DataFrame] = {}
    for name, role in ROLE_NAMES.items():
        frame = manifest[manifest["analysis_role"].eq(role)].copy()
        if name == "graz_internal":
            frame = frame[frame["split"].eq("internal_test")]
        if len(frame) > maximum:
            frame = frame.sample(n=maximum, random_state=seed)
        selected[name] = frame.reset_index(drop=True)
    return selected


@torch.no_grad()
def embed(
    model: nn.Module,
    frame: pd.DataFrame,
    transform,
    device: torch.device,
    workers: int,
) -> np.ndarray:
    loader = DataLoader(
        FractureDataset(frame, transform),
        batch_size=64,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )
    output: list[np.ndarray] = []
    model.eval()
    for images, _, _ in loader:
        output.append(model(images.to(device, non_blocking=True)).cpu().numpy())
    return np.concatenate(output)


def domain_metrics(reference: np.ndarray, target: np.ndarray, seed: int) -> dict[str, float]:
    x = np.vstack([reference, target])
    y = np.concatenate([np.zeros(len(reference)), np.ones(len(target))])
    x = StandardScaler().fit_transform(x)
    classifier = LogisticRegression(
        C=1.0,
        max_iter=2000,
        class_weight="balanced",
        random_state=seed,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probability = cross_val_predict(
        classifier,
        x,
        y,
        cv=folds,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    mean_difference = reference.mean(axis=0) - target.mean(axis=0)
    return {
        "domain_classifier_auroc_5fold": float(roc_auc_score(y, probability)),
        "linear_mmd_squared": float(np.dot(mean_difference, mean_difference)),
        "reference_n": int(len(reference)),
        "target_n": int(len(target)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--max-per-domain", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    project = Path(args.project_root)
    output = project / "experiment" / "main" / "amendment_v2_results" / "domain_shift"
    output.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest(
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv"
    )
    frames = select_frames(manifest, args.max_per_domain, args.seed)

    metadata_rows: list[dict[str, object]] = []
    for name, frame in frames.items():
        width = pd.to_numeric(frame["width"], errors="coerce")
        height = pd.to_numeric(frame["height"], errors="coerce")
        size = pd.to_numeric(frame["bytes"], errors="coerce")
        metadata_rows.append(
            {
                "domain": name,
                "n": len(frame),
                "width_mean": width.mean(),
                "width_sd": width.std(),
                "height_mean": height.mean(),
                "height_sd": height.std(),
                "aspect_ratio_mean": (width / height).mean(),
                "aspect_ratio_sd": (width / height).std(),
                "bytes_mean": size.mean(),
                "bytes_sd": size.std(),
            }
        )
    pd.DataFrame(metadata_rows).to_csv(output / "image_metadata_summary.csv", index=False)

    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0"
    )
    model = EmbeddingModel().to(device)
    embeddings = {
        name: embed(model, frame, transform, device, args.workers)
        for name, frame in frames.items()
    }
    for name, values in embeddings.items():
        np.save(output / f"imagenet_resnet18_embeddings_{name}.npy", values)

    comparisons = {
        "graz_vs_fracatlas": domain_metrics(
            embeddings["graz_internal"], embeddings["fracatlas_hand"], args.seed
        ),
        "graz_vs_ortho": domain_metrics(
            embeddings["graz_internal"], embeddings["ortho_wrist_forearm"], args.seed
        ),
    }
    payload = {
        "analysis": "label-free; fracture labels were not used",
        "embedding_model": "fixed ImageNet ResNet-18",
        "sampling_seed": args.seed,
        "max_per_domain": args.max_per_domain,
        "device": str(device),
        "comparisons": comparisons,
    }
    atomic_json_dump(payload, output / "domain_shift_metrics.json")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

