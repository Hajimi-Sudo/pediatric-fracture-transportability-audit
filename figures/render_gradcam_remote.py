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
RUN = ROOT / "experiment" / "main" / "amendment_v2_results" / "runs" / "convnext_tiny_seed20260725"
CASES = ROOT / "manuscript" / "image_panels" / "figure5_high_confidence_error_cases.csv"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def build_model() -> nn.Module:
    model = models.convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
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
    # Match evaluation transform geometry.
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


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self.forward_handle = target_layer.register_forward_hook(self._forward_hook)
        self.backward_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, predicted_label: int) -> tuple[float, np.ndarray]:
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        prob = float(torch.sigmoid(logit).detach().cpu())
        # Binary classifier: positive evidence is logit; negative evidence is -logit.
        score = logit if predicted_label == 1 else -logit
        score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        gradients = self.gradients
        activations = self.activations
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        cam_np = cam_np - cam_np.min()
        if cam_np.max() > 0:
            cam_np = cam_np / cam_np.max()
        return prob, cam_np

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def overlay(display: Image.Image, cam: np.ndarray) -> np.ndarray:
    base = np.asarray(display).astype("float32") / 255.0
    base_rgb = np.stack([base, base, base], axis=-1)
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.58 * base_rgb + 0.42 * heat, 0, 1)


def main() -> None:
    model = build_model()
    # Last ConvNeXt stage keeps spatial structure and is a standard Grad-CAM hook point.
    target_layer = model.features[-1]
    gradcam = GradCAM(model, target_layer)
    cases = pd.read_csv(CASES)

    records = []
    fig, axes = plt.subplots(2, len(cases), figsize=(3.25 * len(cases), 6.0), dpi=300)
    for col, (_, row) in enumerate(cases.iterrows()):
        display = normalized_display(row["path"])
        x = input_tensor(display)
        prob, cam = gradcam(x, int(row["pred"]))
        over = overlay(display, cam)
        axes[0, col].imshow(display, cmap="gray")
        axes[0, col].set_axis_off()
        axes[1, col].imshow(over)
        axes[1, col].set_axis_off()
        title = f"{row['dataset']}\n{row['error_type']}\ny={int(row['label'])}, pred={int(row['pred'])}, p={float(row['probability']):.3f}"
        axes[0, col].set_title(title, fontsize=8.5)
        axes[1, col].set_title("Grad-CAM overlay", fontsize=8.5)
        records.append(
            {
                "dataset": row["dataset"],
                "error_type": row["error_type"],
                "image_id": row["image_id"],
                "label": int(row["label"]),
                "pred": int(row["pred"]),
                "prediction_probability_csv": float(row["probability"]),
                "prediction_probability_recomputed": prob,
                "target_for_gradcam": "positive_logit" if int(row["pred"]) == 1 else "negative_logit",
                "source_checkpoint": str(RUN / "best_model.pt"),
                "gradcam_hook_layer": "torchvision.models.convnext_tiny.features[-1]",
            }
        )

    fig.suptitle("Illustrative Grad-CAM overlays for high-confidence external errors", fontsize=13, y=0.99)
    fig.text(
        0.5,
        0.012,
        "Heatmaps are qualitative examples from one frozen ConvNeXt-Tiny seed and are not validated localization or causal evidence.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.95])
    fig.savefig(OUT / "figureS1_gradcam_high_confidence_errors.png", bbox_inches="tight")
    fig.savefig(OUT / "figureS1_gradcam_high_confidence_errors.pdf", bbox_inches="tight")
    pd.DataFrame(records).to_csv(OUT / "figureS1_gradcam_high_confidence_errors_manifest.csv", index=False)
    gradcam.close()
    print(OUT / "figureS1_gradcam_high_confidence_errors.png")
    print(OUT / "figureS1_gradcam_high_confidence_errors.pdf")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    main()
