from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms


ROOT = Path(".")
RUN = ROOT / "experiment" / "main" / "amendment_v2_results" / "runs" / "resnet18_seed20260725"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def build_model() -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    checkpoint = torch.load(RUN / "best_model.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def normalized_display(path: str | Path) -> Image.Image:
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
    img = transforms.Resize(256)(img)
    img = transforms.CenterCrop(224)(img)
    return img


def input_tensor(img: Image.Image) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transform(img).unsqueeze(0)


def choose_resnet_errors() -> pd.DataFrame:
    threshold = float(pd.read_json(RUN / "metrics.json")["validation"]["classification_threshold"])
    pred_files = [
        ("FracAtlas", RUN / "predictions_fracatlas_known_benchmark.csv"),
        ("OrthoFrac-XR", RUN / "predictions_ortho_secondary.csv"),
    ]
    rows = []
    for dataset, pred_path in pred_files:
        df = pd.read_csv(pred_path)
        df["label"] = df["label"].astype(float)
        df["probability"] = df["probability"].astype(float)
        df["pred"] = (df["probability"] >= threshold).astype(int)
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
                        "classification_threshold": threshold,
                        "confidence_against_truth": float(r["confidence_against_truth"]),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "figureS1_gradcam_resnet18_high_confidence_errors_manifest.csv", index=False)
    return out


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.fh = target_layer.register_forward_hook(self._forward_hook)
        self.bh = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, predicted_label: int) -> tuple[float, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        prob = float(torch.sigmoid(logit).detach().cpu())
        score = logit if predicted_label == 1 else -logit
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np -= cam_np.min()
        if cam_np.max() > 0:
            cam_np /= cam_np.max()
        return prob, cam_np

    def close(self) -> None:
        self.fh.remove()
        self.bh.remove()


def overlay(display: Image.Image, cam: np.ndarray) -> np.ndarray:
    base = np.asarray(display).astype("float32") / 255.0
    base_rgb = np.stack([base, base, base], axis=-1)
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.58 * base_rgb + 0.42 * heat, 0, 1)


def main() -> None:
    torch.set_num_threads(2)
    model = build_model()
    cases = choose_resnet_errors()
    gradcam = GradCAM(model, model.layer4[-1])
    records = []
    fig, axes = plt.subplots(2, len(cases), figsize=(3.25 * len(cases), 6.0), dpi=300)
    for col, (_, row) in enumerate(cases.iterrows()):
        display = normalized_display(row["path"])
        prob, cam = gradcam(input_tensor(display), int(row["pred"]))
        axes[0, col].imshow(display, cmap="gray")
        axes[0, col].set_axis_off()
        axes[1, col].imshow(overlay(display, cam))
        axes[1, col].set_axis_off()
        title = f"{row['dataset']}\n{row['error_type']}\ny={int(row['label'])}, pred={int(row['pred'])}, p={float(row['probability']):.3f}"
        axes[0, col].set_title(title, fontsize=8.5)
        axes[1, col].set_title("Grad-CAM overlay", fontsize=8.5)
        records.append(
            {
                **row.to_dict(),
                "prediction_probability_recomputed": prob,
                "target_for_gradcam": "positive_logit" if int(row["pred"]) == 1 else "negative_logit",
                "source_checkpoint": str(RUN / "best_model.pt"),
                "gradcam_hook_layer": "torchvision.models.resnet18.layer4[-1]",
            }
        )
    fig.suptitle("Illustrative Grad-CAM overlays for ResNet18 high-confidence external errors", fontsize=13, y=0.99)
    fig.text(
        0.5,
        0.012,
        "Heatmaps are qualitative examples from one frozen ResNet18 seed and are not validated localization or causal evidence.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.95])
    fig.savefig(OUT / "figureS1_gradcam_resnet18_high_confidence_errors.png", bbox_inches="tight")
    fig.savefig(OUT / "figureS1_gradcam_resnet18_high_confidence_errors.pdf", bbox_inches="tight")
    pd.DataFrame(records).to_csv(OUT / "figureS1_gradcam_resnet18_high_confidence_errors_manifest.csv", index=False)
    gradcam.close()
    print(OUT / "figureS1_gradcam_resnet18_high_confidence_errors.png")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
