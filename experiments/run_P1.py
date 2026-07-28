#!/usr/bin/env python3
"""P1: train ResNet-18 on frozen GRAZ splits and unlock external test once."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import models, transforms

from pilot_common import (
    FractureDataset,
    MANIFEST_SHA256,
    SEED,
    atomic_json_dump,
    binary_metrics,
    bootstrap_auroc,
    choose_youden_threshold,
    prediction_frame,
    save_environment,
    seed_everything,
    verify_manifest,
)


def build_transforms() -> tuple[object, object]:
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    train = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.RandomRotation(degrees=7),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train, evaluation


def make_loader(
    frame: pd.DataFrame,
    transform,
    batch_size: int,
    workers: int,
    shuffle: bool,
) -> tuple[FractureDataset, DataLoader]:
    dataset = FractureDataset(frame, transform)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
        drop_last=False,
    )
    return dataset, loader


@torch.no_grad()
def infer(model, loader, device) -> tuple[list[int], np.ndarray, np.ndarray]:
    model.eval()
    indices: list[int] = []
    labels: list[float] = []
    probabilities: list[float] = []
    for images, target, batch_indices in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images).squeeze(1)
        probability = torch.sigmoid(logits)
        indices.extend(batch_indices.cpu().tolist())
        labels.extend(target.cpu().numpy().tolist())
        probabilities.extend(probability.cpu().numpy().tolist())
    return indices, np.asarray(labels), np.asarray(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    project = Path(args.project_root)
    output = project / "experiment" / "main" / "pilot_results"
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = (
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv"
    )

    seed_everything()
    manifest = verify_manifest(manifest_path)
    train_frame = manifest[
        manifest["analysis_role"].eq("development_source_graz")
        & manifest["split"].eq("train")
    ].copy()
    validation_frame = manifest[
        manifest["analysis_role"].eq("development_source_graz")
        & manifest["split"].eq("validation")
    ].copy()
    internal_frame = manifest[
        manifest["analysis_role"].eq("development_source_graz")
        & manifest["split"].eq("internal_test")
    ].copy()
    external_frame = manifest[
        manifest["analysis_role"].eq("external_primary_fracatlas_hand")
    ].copy()

    expected_counts = {
        "train": 14117,
        "validation": 2077,
        "internal_test": 4133,
        "external_primary": 1249,
    }
    observed_counts = {
        "train": len(train_frame),
        "validation": len(validation_frame),
        "internal_test": len(internal_frame),
        "external_primary": len(external_frame),
    }
    if observed_counts != expected_counts:
        raise RuntimeError(
            f"Frozen role counts changed: {observed_counts} != {expected_counts}"
        )

    train_transform, evaluation_transform = build_transforms()
    if args.smoke_test:
        smoke_frames = [
            train_frame.head(8),
            validation_frame.head(8),
            internal_frame.head(8),
            external_frame.head(8),
        ]
        for frame in smoke_frames:
            dataset = FractureDataset(frame, evaluation_transform)
            for index in range(len(dataset)):
                image, label, _ = dataset[index]
                if image.shape != (3, 224, 224) or not torch.isfinite(image).all():
                    raise RuntimeError("Smoke-test tensor validation failed.")
                if label.item() not in (0.0, 1.0):
                    raise RuntimeError("Smoke-test label validation failed.")
        atomic_json_dump(
            {
                "status": "passed",
                "manifest_sha256": MANIFEST_SHA256,
                "counts": observed_counts,
            },
            output / "smoke_test.json",
        )
        print("SMOKE_TEST_PASSED")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Pilot training run.")
    device = torch.device("cuda:0")
    weights = None if args.no_pretrained else models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)

    train_dataset, train_loader = make_loader(
        train_frame,
        train_transform,
        args.batch_size,
        args.workers,
        shuffle=True,
    )
    _, validation_loader = make_loader(
        validation_frame,
        evaluation_transform,
        args.batch_size,
        args.workers,
        shuffle=False,
    )
    _, internal_loader = make_loader(
        internal_frame,
        evaluation_transform,
        args.batch_size,
        args.workers,
        shuffle=False,
    )
    _, external_loader = make_loader(
        external_frame,
        evaluation_transform,
        args.batch_size,
        args.workers,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler(enabled=True)
    history: list[dict[str, float]] = []
    best_auroc = -float("inf")
    epochs_without_improvement = 0
    start_time = time.time()
    best_path = output / "best_model.pt"

    config = vars(args).copy()
    config.update(
        {
            "seed": SEED,
            "manifest_sha256": MANIFEST_SHA256,
            "counts": observed_counts,
            "model": "torchvision_resnet18_imagenet",
            "selection_metric": "validation_auroc",
            "external_locked_until_checkpoint_selected": True,
        }
    )
    atomic_json_dump(config, output / "config.json")
    save_environment(output / "environment.txt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, target, _ in train_loader:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images).squeeze(1)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(target)
            seen += len(target)

        val_indices, val_labels, val_probability = infer(
            model, validation_loader, device
        )
        val_auroc = float(roc_auc_score(val_labels, val_probability))
        record = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "validation_auroc": val_auroc,
            "elapsed_seconds": time.time() - start_time,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(json.dumps(record), flush=True)

        if val_auroc > best_auroc + 1e-5:
            best_auroc = val_auroc
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_auroc": val_auroc,
                    "config": config,
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    prediction_sets: dict[str, pd.DataFrame] = {}
    for name, source, loader in (
        ("validation", validation_frame, validation_loader),
        ("internal_test", internal_frame, internal_loader),
        ("external_primary", external_frame, external_loader),
    ):
        indices, labels, probabilities = infer(model, loader, device)
        predictions = prediction_frame(source, indices, labels, probabilities)
        predictions.to_csv(output / f"predictions_{name}.csv", index=False)
        prediction_sets[name] = predictions

    validation_threshold = choose_youden_threshold(
        prediction_sets["validation"]["label"].to_numpy(),
        prediction_sets["validation"]["probability"].to_numpy(),
    )
    metrics = {
        name: binary_metrics(
            frame["label"].to_numpy(),
            frame["probability"].to_numpy(),
            validation_threshold,
        )
        for name, frame in prediction_sets.items()
    }
    metrics["internal_test"]["auroc_bootstrap"] = bootstrap_auroc(
        prediction_sets["internal_test"],
        group_column="patient_id",
        iterations=args.bootstrap_iterations,
        seed=SEED + 1,
    )
    metrics["external_primary"]["auroc_bootstrap"] = bootstrap_auroc(
        prediction_sets["external_primary"],
        group_column=None,
        iterations=args.bootstrap_iterations,
        seed=SEED + 2,
    )
    metrics["external_primary_multiscan0"] = binary_metrics(
        prediction_sets["external_primary"]
        .query("multiscan == 0")["label"]
        .to_numpy(),
        prediction_sets["external_primary"]
        .query("multiscan == 0")["probability"]
        .to_numpy(),
        validation_threshold,
    )
    metrics["external_primary_multiscan0"]["auroc_bootstrap"] = bootstrap_auroc(
        prediction_sets["external_primary"].query("multiscan == 0").reset_index(drop=True),
        group_column=None,
        iterations=args.bootstrap_iterations,
        seed=SEED + 3,
    )
    metrics["cross_domain"] = {
        "auroc_gap_external_minus_internal": (
            metrics["external_primary"]["auroc"]
            - metrics["internal_test"]["auroc"]
        ),
        "ece_increase_external_minus_internal": (
            metrics["external_primary"]["ece_15"]
            - metrics["internal_test"]["ece_15"]
        ),
    }
    metrics["run"] = {
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_auroc": float(checkpoint["validation_auroc"]),
        "elapsed_seconds": time.time() - start_time,
        "gpu": torch.cuda.get_device_name(0),
    }
    atomic_json_dump(metrics, output / "p1_metrics.json")
    (output / "P1_DONE").write_text("done\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
