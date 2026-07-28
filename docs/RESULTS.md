# Experiment Results

The completed run used ImageNet-pretrained ResNet-18, seed 20260725, five
epochs, and the frozen manifest. Best checkpoint selection used GRAZ validation
AUROC only.

| Dataset | n | AUROC | 95% CI | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| GRAZ validation | 2,077 | 0.9662 | — | 0.9849 | 0.0638 | 0.0258 |
| GRAZ internal test | 4,133 | 0.9650 | 0.9581–0.9713 | 0.9835 | 0.0663 | 0.0241 |
| FracAtlas hand external | 1,249 | 0.5447 | 0.5087–0.5815 | 0.3625 | 0.3995 | 0.4139 |
| FracAtlas hand, `multiscan==0` | 1,143 | 0.5389 | 0.4974–0.5783 | 0.3429 | 0.4046 | 0.4258 |

At the confidence threshold that retained 80% of GRAZ validation images,
external coverage was 27.3%. External error increased from 52.4% to 61.0%;
relative risk reduction was -16.3%.

Decision: the external AUROC is below the prespecified 0.65 stop line. Do not
run the Full block or tune against the observed external results.

## Protocol Amendment v2 results

The original decision above remains unchanged. After the Signal Gate failed,
Protocol Amendment v2 treated FracAtlas as a **known post-gate benchmark** and
tested whether the failure reproduced across five fixed seeds and a second
fixed architecture. External results were not used for checkpoint,
hyperparameter, architecture, calibration, or threshold selection.

| Architecture | Dataset | AUROC, mean ± SD | AUPRC, mean ± SD | ECE, mean ± SD |
|---|---|---:|---:|---:|
| ResNet18 | GRAZ internal test | 0.9617 ± 0.0022 | 0.9820 ± 0.0009 | 0.0571 ± 0.0380 |
| ResNet18 | FracAtlas known benchmark | 0.5630 ± 0.0300 | 0.3786 ± 0.0252 | 0.4224 ± 0.0317 |
| ResNet18 | Ortho wrist/forearm secondary | 0.7375 ± 0.0339 | 0.8225 ± 0.0283 | 0.1641 ± 0.0340 |
| ConvNeXt-Tiny | GRAZ internal test | 0.9634 ± 0.0017 | 0.9833 ± 0.0009 | 0.0441 ± 0.0241 |
| ConvNeXt-Tiny | FracAtlas known benchmark | 0.5914 ± 0.0440 | 0.3828 ± 0.0444 | 0.2606 ± 0.1449 |
| ConvNeXt-Tiny | Ortho wrist/forearm secondary | 0.7569 ± 0.0448 | 0.8375 ± 0.0395 | 0.1583 ± 0.0153 |

All ten internal-test AUROCs were between 0.9590 and 0.9662. FracAtlas ranged
from 0.5388 to 0.6505; the all-run mean was 0.5772 ± 0.0385. Ortho ranged from
0.6833 to 0.8005; the all-run mean was 0.7472 ± 0.0388. The mean
FracAtlas-minus-internal AUROC gap was -0.3987 for ResNet18 and -0.3720 for
ConvNeXt-Tiny.

The validation-derived 80%-coverage confidence rule transferred poorly to
FracAtlas. Mean achieved coverage was only 20.6% for ResNet18 and 19.8% for
ConvNeXt-Tiny. Mean risk increased from 0.5768 to 0.5944 for ResNet18 and from
0.4396 to 0.5439 for ConvNeXt-Tiny. In contrast, the same rule reduced risk on
GRAZ internal testing and showed a directional reduction on the small Ortho
secondary set.

The label-free domain analysis found near-perfect separability of dataset
source from fixed ImageNet embeddings:

| Comparison | Domain-classifier AUROC | Linear MMD² |
|---|---:|---:|
| GRAZ vs FracAtlas | 0.999996 | 131.30 |
| GRAZ vs Ortho | 0.999269 | 100.86 |

These measurements demonstrate strong source differences but do not identify a
single causal mechanism. The observed anatomy, population, acquisition, aspect
ratio, and label-ontology differences remain entangled.

Paired image bootstrap of the mean metric across the five fixed seeds provided
the following sampling intervals:

| Architecture | External dataset | AUROC mean | Image-bootstrap 95% CI | Seed SD |
|---|---|---:|---:|---:|
| ResNet18 | FracAtlas | 0.5630 | 0.5352–0.5890 | 0.0300 |
| ConvNeXt-Tiny | FracAtlas | 0.5914 | 0.5676–0.6168 | 0.0440 |
| ResNet18 | Ortho | 0.7375 | 0.6882–0.7879 | 0.0339 |
| ConvNeXt-Tiny | Ortho | 0.7569 | 0.7062–0.8069 | 0.0448 |

The intervals are image-level because external patient identifiers are absent;
they may underestimate uncertainty under unknown within-patient clustering.
AUPRC and Brier intervals are stored in
`final_reporting/external_metric_uncertainty.json`.

The calibration figure
`figures/amendment_v2_calibration_curves.png` visually confirms that internal
probabilities track observed fractions much more closely than FracAtlas
probabilities.

Observable source differences were also large. Target-minus-GRAZ standardized
mean differences for FracAtlas were -0.97 for height, -2.74 for file bytes, and
+2.46 for aspect ratio; for Ortho they were +3.51 for width, +2.62 for height,
-1.81 for file bytes, and +1.47 for aspect ratio. These are acquisition/file
descriptors, not causal mediators.

Amendment decision: the failure on the known FracAtlas benchmark is
reproducible across the tested seeds and architectures. The suitable paper
framing is a public-data negative-transfer and dataset-audit study, not a
successful external clinical validation.

## PediURF positive-only pediatric forearm stress test

PediURF was added after the Pediatric Radiology targeting discussion as an
additional public pediatric forearm dataset. It was **not** used for training,
checkpoint selection, architecture selection, calibration, or threshold tuning.
Because the released PediURF task is fracture-type classification and the
available images used here are fracture-positive pediatric ulna/radius cases,
this analysis is not a binary external validation set. AUROC, specificity, and
calibration are not defined. The appropriate endpoint is sensitivity/false
negative behavior when the already frozen GRAZ-validation-derived thresholds
are transferred to PediURF official test images.

Manifest audit: 10,530 PediURF images were extracted. The official test split
contained 2,106 images; one exact duplicate noncanonical image was excluded,
leaving 2,105 readable positive test images for the primary analysis.

| Architecture | Runs | Mean probability, mean ± SD | Sensitivity at GRAZ threshold, mean ± SD | False-negative rate, mean ± SD | Selective coverage, mean ± SD | Selective sensitivity, mean ± SD |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 | 5 | 0.7312 ± 0.0625 | 0.7413 ± 0.2464 | 0.2587 ± 0.2464 | 0.3149 ± 0.1030 | 0.9887 ± 0.0081 |
| ConvNeXt-Tiny | 5 | 0.6155 ± 0.1300 | 0.5672 ± 0.1087 | 0.4328 ± 0.1087 | 0.3506 ± 0.1415 | 0.9010 ± 0.1230 |

The result strengthens the safety-audit framing rather than a clinical
performance claim. On a pediatric forearm positive-only public test split, the
fixed internal thresholds missed a substantial fraction of positive fracture
images, especially for ConvNeXt-Tiny. Selective prediction retained only about
one third of PediURF images, although the retained subset had higher
sensitivity. These findings indicate that even an anatomically closer pediatric
public dataset cannot be treated as proof of deployable binary fracture
detection performance without matched negative cases, patient-level clinical
validation, and reader comparison.
