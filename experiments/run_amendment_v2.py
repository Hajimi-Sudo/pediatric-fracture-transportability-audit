#!/usr/bin/env python3
"""Protocol Amendment v2: fixed multi-seed, multi-architecture robustness runs."""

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
from sklearn.metrics import roc_auc_score
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from torchvision import models, transforms

from pilot_common import (
    FractureDataset,
    MANIFEST_SHA256,
    atomic_json_dump,
    binary_metrics,
    bootstrap_auroc,
    choose_youden_threshold,
    prediction_frame,
    save_environment,
    seed_everything,
    verify_manifest,
)


ALLOWED_SEEDS = (20260725, 20260726, 20260727, 20260728, 20260729)
ARCHITECTURES = (
    "resnet18",
    "convnext_tiny",
    "densenet121",
    "efficientnet_b0",
    "swin_tiny",
)
BATCH_SIZES = {
    "resnet18": 64,
    "convnext_tiny": 32,
    "densenet121": 32,
    "efficientnet_b0": 32,
    "swin_tiny": 16,
}
EXPECTED_COUNTS = {
    "train": 14117,
    "validation": 2077,
    "internal_test": 4133,
    "fracatlas_known_benchmark": 1249,
    "ortho_secondary": 253,
}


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
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        FractureDataset(frame, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        generator=generator,
        drop_last=False,
    )


def build_model(name: str, pretrained: bool) -> nn.Module:
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
        return model
    if name == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
        return model
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        return model
    if name == "swin_tiny":
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, 1)
        return model
    raise ValueError(f"Unsupported architecture: {name}")


@torch.no_grad()
def infer(model, loader, device) -> tuple[list[int], np.ndarray, np.ndarray]:
    model.eval()
    indices: list[int] = []
    labels: list[float] = []
    probabilities: list[float] = []
    for images, target, batch_indices in loader:
        images = images.to(device, non_blocking=True)
        probability = torch.sigmoid(model(images).squeeze(1))
        indices.extend(batch_indices.cpu().tolist())
        labels.extend(target.numpy().tolist())
        probabilities.extend(probability.cpu().numpy().tolist())
    return indices, np.asarray(labels), np.asarray(probabilities)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        default=".",
    )
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    if args.seed not in ALLOWED_SEEDS:
        raise ValueError(f"Seed {args.seed} is not protocol-approved: {ALLOWED_SEEDS}")
    if args.epochs != 5:
        raise ValueError("Protocol Amendment v2 fixes epochs at 5.")

    batch_size = BATCH_SIZES[args.architecture]
    seed_everything(args.seed)
    project = Path(args.project_root)
    run_id = f"{args.architecture}_seed{args.seed}"
    output = project / "experiment" / "main" / "amendment_v2_results" / "runs" / run_id
    output.mkdir(parents=True, exist_ok=True)
    manifest = verify_manifest(
        project / "data" / "metadata" / "splits" / "frozen_manifest_v1.csv"
    )

    frames = {
        "train": manifest.query(
            "analysis_role == 'development_source_graz' and split == 'train'"
        ).copy(),
        "validation": manifest.query(
            "analysis_role == 'development_source_graz' and split == 'validation'"
        ).copy(),
        "internal_test": manifest.query(
            "analysis_role == 'development_source_graz' and split == 'internal_test'"
        ).copy(),
        "fracatlas_known_benchmark": manifest.query(
            "analysis_role == 'external_primary_fracatlas_hand'"
        ).copy(),
        "ortho_secondary": manifest.query(
            "analysis_role == 'external_secondary_orthofrac_wrist_forearm'"
        ).copy(),
    }
    observed = {name: len(frame) for name, frame in frames.items()}
    if observed != EXPECTED_COUNTS:
        raise RuntimeError(f"Frozen role counts changed: {observed} != {EXPECTED_COUNTS}")

    train_transform, evaluation_transform = build_transforms()
    if args.smoke_test:
        model = build_model(args.architecture, pretrained=False)
        sample = FractureDataset(frames["train"].head(4), evaluation_transform)
        images = torch.stack([sample[index][0] for index in range(len(sample))])
        logits = model(images).squeeze(1)
        if logits.shape != (4,) or not torch.isfinite(logits).all():
            raise RuntimeError("Model smoke test failed.")
        print(json.dumps({"status": "passed", "run_id": run_id, "counts": observed}))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    device = torch.device(args.device)
    model = build_model(args.architecture, pretrained=not args.no_pretrained).to(device)
    loaders = {
        name: make_loader(
            frame,
            train_transform if name == "train" else evaluation_transform,
            batch_size,
            args.workers,
            shuffle=name == "train",
            seed=args.seed,
        )
        for name, frame in frames.items()
    }

    config = {
        "protocol": "PROTOCOL_AMENDMENT_V2",
        "post_gate_status": "FracAtlas result observed before this run",
        "architecture": args.architecture,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": batch_size,
        "workers": args.workers,
        "learning_rate": 3e-4,
        "weight_decay": 1e-4,
        "patience": 2,
        "manifest_sha256": MANIFEST_SHA256,
        "counts": observed,
        "external_used_for_selection": False,
    }
    atomic_json_dump(config, output / "config.json")
    save_environment(output / "environment.txt")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler(enabled=True)
    history: list[dict[str, float]] = []
    best_auroc = -np.inf
    stale = 0
    best_path = output / "best_model.pt"
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for images, target, _ in loaders["train"]:
            images = images.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images).squeeze(1)
                loss = criterion(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * len(target)
            seen += len(target)

        _, labels, probability = infer(model, loaders["validation"], device)
        val_auroc = float(roc_auc_score(labels, probability))
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / seen,
                "validation_auroc": val_auroc,
                "elapsed_seconds": time.time() - started,
            }
        )
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(json.dumps(history[-1]), flush=True)
        if val_auroc > best_auroc + 1e-5:
            best_auroc = val_auroc
            stale = 0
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
            stale += 1
            if stale >= 2:
                break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    prediction_sets: dict[str, pd.DataFrame] = {}
    for name in ("validation", "internal_test", "fracatlas_known_benchmark", "ortho_secondary"):
        indices, labels, probability = infer(model, loaders[name], device)
        prediction = prediction_frame(frames[name], indices, labels, probability)
        prediction.to_csv(output / f"predictions_{name}.csv", index=False)
        prediction_sets[name] = prediction

    threshold = choose_youden_threshold(
        prediction_sets["validation"]["label"].to_numpy(),
        prediction_sets["validation"]["probability"].to_numpy(),
    )
    metrics = {
        name: binary_metrics(
            prediction["label"].to_numpy(),
            prediction["probability"].to_numpy(),
            threshold,
        )
        for name, prediction in prediction_sets.items()
    }
    metrics["internal_test"]["auroc_bootstrap"] = bootstrap_auroc(
        prediction_sets["internal_test"],
        group_column="patient_id",
        iterations=args.bootstrap_iterations,
        seed=args.seed + 100,
    )
    for offset, name in enumerate(("fracatlas_known_benchmark", "ortho_secondary"), 200):
        metrics[name]["auroc_bootstrap"] = bootstrap_auroc(
            prediction_sets[name],
            group_column=None,
            iterations=args.bootstrap_iterations,
            seed=args.seed + offset,
        )
    metrics["run"] = {
        "run_id": run_id,
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_auroc": float(checkpoint["validation_auroc"]),
        "elapsed_seconds": time.time() - started,
        "gpu": torch.cuda.get_device_name(0),
    }
    atomic_json_dump(metrics, output / "metrics.json")
    (output / "DONE").write_text("done\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    main()
