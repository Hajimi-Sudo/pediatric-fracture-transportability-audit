# Experiment Tracker

| Stage | Status | Evidence |
|---|---|---|
| CPU data audit | completed | `data/metadata/audit/` |
| Frozen leakage-aware manifest | completed | SHA-256 `8d9a327348425ae432b7967232e9ceea40dcf70ef6cfa50f587523a79688f745` |
| Thesis pre-deploy review | completed | 8/10, READY, 0 blockers |
| Pilot code review round 1 | blocked and fixed | external threshold leakage |
| Pilot code review round 2 | passed | 7/10, 0 blockers |
| P1 training/evaluation | completed | best epoch 5; GRAZ internal AUROC 0.9650; FracAtlas external AUROC 0.5447 |
| P2 selective prediction | completed | locked-threshold external relative risk reduction -16.3% |
| Signal Gate | failed | external AUROC <0.65 |
| Full experiments | stopped | prohibited by prespecified gate |
| Protocol Amendment v2 | completed | post-gate robustness audit; FracAtlas explicitly known/observed |
| Amendment code review | passed | 0 blockers |
| Amendment pre-deploy review | passed | 7/10, READY, 0 blockers |
| Multi-seed ResNet18 | completed | 5/5 seeds; FracAtlas AUROC 0.5630 ± 0.0300 |
| Multi-seed ConvNeXt-Tiny | completed | 5/5 seeds; FracAtlas AUROC 0.5914 ± 0.0440 |
| Ortho secondary replication | completed | all-run AUROC 0.7472 ± 0.0388; n=253, no patient IDs |
| Confidence/failure-mode audit | completed | validation-derived rejection worsened FracAtlas mean risk |
| Label-free domain analysis | completed | GRAZ-vs-FracAtlas domain AUROC 0.999996 |
| External uncertainty completion | completed | paired image bootstrap CIs for AUROC/AUPRC/Brier; unknown patient clustering disclosed |
| Calibration figure | completed | `figures/amendment_v2_calibration_curves.png` |
| Post-results external review | completed | 7/10, Ready with minor revisions, 0 experimental blockers |
| Result integrity verification | passed | 10 runs, 40 metric rows, 30 confidence rows, frozen configs and prediction counts verified |
| PediURF data upload and audit | completed | GPU server; 10,530 images; official test 2,106 raw / 2,105 included after one exact duplicate exclusion |
| PediURF positive-only stress test | completed | frozen ResNet18 and ConvNeXt-Tiny, 5 seeds each; no PediURF tuning or selection |
| PediURF result interpretation | completed | positive-only endpoint: sensitivity/FNR only; AUROC, specificity, and calibration not defined |

Final status: **Original performance route stopped; amended negative-transfer
audit completed, Pediatric Radiology-oriented PediURF positive-only stress test
added, and manuscript update in progress.**
