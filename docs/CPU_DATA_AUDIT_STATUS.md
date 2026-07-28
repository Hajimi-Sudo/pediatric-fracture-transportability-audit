# CPU data audit status

Audit completed on 2026-07-25 before any GPU training.

## Integrity and inventory

- All seven downloaded archives passed the published MD5 checks and ZIP CRC tests.
- 25,905 image files were inventoried: 20,327 GRAZPEDWRI-DX, 4,085
  FracAtlas, and 1,493 OrthoFrac-XR.
- 25,846 images passed strict full-image decoding.
- 59 FracAtlas non-fracture JPEGs are truncated in the verified source archive.
  Exclude them from the primary analysis; do not silently enable a
  truncated-image loader.

## Metadata and endpoint decisions

- GRAZPEDWRI-DX provides 6,091 patient identifiers and 10,699
  patient-study combinations. Splits must be patient-grouped.
- FracAtlas provides no patient identifier. Its 4,085 files represent 4,083
  metadata image IDs because `IMG0003375.jpg` and `IMG0003376.jpg` are
  byte-identical copies placed in both class folders. The metadata labels both
  as fractured.
- OrthoFrac-XR provides image identifiers but no patient identifiers.
- For the primary acute-fracture endpoint, OrthoFrac-XR contributes 568
  fracture and 576 non-fracture images. Its 349 `post_fracture` images remain
  excluded as an ambiguous clinical category.

## Leakage audit

- There are 26 exact duplicate groups.
- Nine exact groups cross FracAtlas and OrthoFrac-XR, proving dataset overlap.
- dHash screening produced 747 non-exact cross-dataset candidates at Hamming
  distance <= 4: 29 FracAtlas/GRAZPEDWRI-DX, 567
  FracAtlas/OrthoFrac-XR, and 151 GRAZPEDWRI-DX/OrthoFrac-XR.
- Independent normalized-pixel screening reduced those 747 candidates to one
  priority pair. Side-by-side review confirmed FracAtlas `IMG0002846.jpg` and
  OrthoFrac-XR `proximal_134.jpg` are the same radiograph under different JPEG
  encodings. The OrthoFrac-XR copy is quarantined.
- The remaining 746 dHash candidates were low-similarity collisions and were
  not automatically excluded.

## Go/no-go decision

Do not start the main GPU experiment yet. The next CPU step is to produce a
frozen, leakage-aware split manifest:

1. exclude the 59 strictly unreadable FracAtlas files;
2. collapse exact duplicates into one leakage group;
3. keep GRAZPEDWRI-DX patient groups intact;
4. disclose that patient-level independence cannot be verified for FracAtlas
   and OrthoFrac-XR;
5. manually or quantitatively adjudicate the 747 cross-dataset perceptual
   candidates;
6. freeze the split and exclusion manifests before model fitting.

The audit evidence is stored in `data/metadata/audit/`.
