# BharatPotHole India experiment

The [BharatPotHole dataset](https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole)
contains 7,074 Indian dashcam frames and pothole annotations. The publisher's
[iWatchRoad paper](https://doi.org/10.1145/3799830.3799873) describes manual
annotation. The downloaded Kaggle version reports CC BY-SA 4.0; the included
Roboflow export metadata says CC BY 4.0. Check the source terms and attribution
requirements before redistributing material. The ZIP does not include original
videos; the provided images were stretched to 640×640. See the project notes for
provenance and the related preprint on split leakage.

The archive has 7,074 images and labels and passed ZIP CRC checks. Filenames
contain inferred recording dates, clip IDs and frame numbers. `audit.py` parses
box and polygon labels (the latter converted to enclosing boxes) and detects
publisher-split overlap. `prepare.py` deduplicates inferred source frame IDs,
excludes two groups with conflicting box counts, holds out 2025-05-30 for test
and 2025-05-07 for validation, and samples 700 train frames across inferred
clips. Near-duplicates within four pHash bits of holdouts are excluded from
training, and validation frames near the test set are excluded. Dates and IDs
are inferred, not verified journey IDs; footage from a common location or route
could still cross dates.

`train.py` mixes those 700 frames with 600 Indian RDD2022 frames, 60 patch-only
Attain frames and 100 HRP4K frames, starting from the earlier India recovery
checkpoint. `evaluate.py` compares the previous two-checkpoint ensemble with
an ensemble where the India checkpoint is replaced by this candidate, using
fixed input size, confidence and NMS. No test frames select the checkpoint.
The RDD, Attain and HRP4K groups retain their previous provenance limitations.

The visual comparison is a sampled slideshow of 99 dataset frames from the
held-out clip selected before inference. Its display rate is artificial; it is
not the source video. The author labels are not newly reviewed in this project.
Original dataset annotations may be incomplete or inaccurate.

## Results

At the existing 0.10 confidence threshold, matching predictions to labeled
boxes at IoU 0.5, the old and candidate ensembles produced:

| Evaluation set | Labeled boxes | Matched before → after | Unmatched predictions before → after |
| --- | ---: | ---: | ---: |
| BharatPotHole, held-out date (373 frames) | 208 | 3 → 8 | 7 → 45 |
| Previous India RDD evaluation (100 frames) | 116 | 10 → 21 | 8 → 37 |

These are frame-level counts, not independent physical potholes. The previous
RDD set was inspected in earlier experiments. On 50 patch-only SVRDD images,
images with any candidate increased from 6 to 14; candidate boxes overlapping
a labeled patch at IoU 0.3 or greater remained at 1. These images are not an
Indian dashcam test. Unmatched predictions are not necessarily confirmed false
positives because annotations can be incomplete.

At confidence 0.25, the held-out Bharat set had 0 → 3 matched boxes and 0 → 1
unmatched predictions; the RDD set had 3 → 6 matches and zero unmatched
predictions in either version. These small counts do not establish an optimal
threshold. The candidate finds more labels but its recall remains low and the
increase in unmatched alerts at the existing threshold is substantial, so it
has not replaced the existing default model. Full per-frame results are in
`runs/bharatpothole/evaluation.json`.

Run from the repo root after acquiring and safely extracting the version-2 ZIP
into `runs/bharatpothole/raw/`:

```bash
.venv-publication/bin/python experiments/bharatpothole/audit.py
.venv-publication/bin/python experiments/bharatpothole/prepare.py
.venv-publication/bin/python experiments/bharatpothole/train.py
.venv-publication/bin/python experiments/bharatpothole/evaluate.py
```

Data, models and reports are local under ignored `runs/`. This remains a
research experiment and is not a driving decision system.
