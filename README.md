# Pediatric fracture transportability audit

This repository contains the code, frozen metadata manifests, aggregate results, and figure-generation scripts for a public-dataset transportability audit of pediatric upper-limb fracture AI.

## Study overview

The study evaluates whether high internal performance on GRAZPEDWRI-DX pediatric wrist radiographs transfers to public external fracture datasets. Models and operating thresholds are selected only on the GRAZ validation set, then frozen for testing on GRAZ internal test data, FracAtlas hand radiographs, OrthoFrac-XR wrist/forearm images, and fracture-positive PediURF pediatric ulna/radius images.

## Public datasets

The raw radiographs are not redistributed in this repository. Download them from the original providers and place them under `data/extracted/` before rerunning image-level experiments.

- GRAZPEDWRI-DX: https://doi.org/10.6084/m9.figshare.14825193
- FracAtlas: https://doi.org/10.6084/m9.figshare.22363012
- PediURF: https://doi.org/10.6084/m9.figshare.29998954
- OrthoFrac-XR: https://doi.org/10.6084/m9.figshare.32021085

## Repository layout

```text
src/data/             Dataset download, audit, duplicate-screening, and manifest-building utilities
experiments/          Training, internal/external evaluation, calibration, selective prediction, and PediURF stress-test scripts
figures/              Publication-figure and Grad-CAM rendering scripts
data/metadata/        Frozen manifests and duplicate-screening records, with local paths sanitized
results/              Aggregate result tables used in the manuscript
docs/                 Protocol, data-access notes, audit status, and result summaries
```

## Reproducibility notes

1. Download raw images from the dataset links above.
2. Arrange extracted data under `data/extracted/` or pass `--project-root` to the scripts.
3. Use the frozen manifests in `data/metadata/splits/` for the reported analyses.
4. Do not use PediURF or FracAtlas for model selection; they are external stress tests only in this study design.
5. Large model checkpoints and raw radiographs are intentionally excluded from this repository.

## Minimal environment

The experiments were run with Python 3.10+ and PyTorch. Core dependencies are listed in `requirements.txt`. GPU acceleration is recommended for full multi-seed reruns.

## License

No project license has been assigned yet. Add an explicit license before making the repository public beyond manuscript review/reproduction use.
