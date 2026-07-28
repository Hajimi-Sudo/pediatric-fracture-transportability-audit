# Public Dataset CPU Audit

- Total canonical images: 25905
- Readable: 25846
- Unreadable: 59
- Exact duplicate groups: 26
- Cross-dataset exact duplicate groups: 9
- Perceptual pairs (dHash Hamming <= 4): 50747
- Cross-dataset perceptual pairs: 747
- Within-dataset perceptual output capped: True

## Dataset structure

- GRAZPEDWRI-DX: 20327 images, 6091 patients, 10699 studies.
- FracAtlas: 4085 images and 4083 metadata rows; no patient ID.
- FracAtlas contains two duplicated filenames copied into both class folders (`IMG0003375.jpg`, `IMG0003376.jpg`); metadata labels both as fractured and the duplicate files are byte-identical.
- OrthoFrac-XR: 1493 images and 1493 metadata rows; no patient ID.

## Primary-analysis warnings

- FracAtlas cannot support a verified patient-level split from the released metadata. `multiscan` is not a patient identifier.
- OrthoFrac-XR `id` is an image identifier; the release does not provide a patient identifier.
- OrthoFrac-XR `post_fracture` images are excluded from the primary acute-fracture binary mapping unless a defensible ontology is supplied.
- GRAZ image-level fracture mapping uses `fracture_visible`; patient/study-level labels must aggregate views within study.
- Near-duplicate candidates require manual review before final splits; dHash alone is not ground truth for exclusion.
- 59 FracAtlas JPEGs fail strict full-image decoding as truncated source files and should be excluded from the primary analysis.
