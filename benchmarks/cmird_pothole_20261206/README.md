# CMIRD pothole experiment

This is an **exploratory, poor-performing detector**, not a validated driving feature. It compares two ensembles on the same labeled road frames at confidence 0.10 and match IoU 0.5. Both ensembles use the same HRP checkpoint; the other checkpoint changes from the prior CMIRD model to a new candidate trained on an Apple M5 GPU.

| Previously inspected frame set | Labeled boxes matched, before → after | Unmatched predictions, before → after |
| --- | ---: | ---: |
| CMIRD `video_23`: 192 frames, 104 labels | 2 → 3 | 71 → 142 |
| BharatPotHole date split: 373 frames, 208 labels | 9 → 14 | 40 → 60 |

The CMIRD candidate has **2.9% frame-box recall** at this threshold. A lower confidence selected on a separate CMIRD validation group matched 4 of 104 test boxes but gave 230 unmatched predictions. This is a worse alert trade-off, not a production setting. Unmatched predictions may represent annotation omissions or inaccurate boxes, so they are not all confirmed false alarms. Frames can show the same pothole repeatedly. The test groups were examined in earlier development and cannot be treated as a fresh final test; filename video IDs also do not prove journey independence.

The M5 experiment trained for 15 epochs at 960 pixels, starting from the previous checkpoint. It used 148 distinct CMIRD training frames with pothole labels, 369 frames without pothole labels, and 700 replay frames from earlier training. Positive CMIRD frames appeared four times for stochastic augmentation; the copies are not new observations. The validation group, `video_05`, selected both checkpoint and alternative threshold; `video_23` was excluded from this run's training and validation. Some archive images of uncertain geographic provenance were excluded. Results show that more data and independently reviewed labels are needed; the new checkpoint did not replace the existing default.

## Evidence and reproduction

[Machine-readable summary and hashes](summary.json) · [Preparation and training](../../experiments/cmird_gpu/README.md) · [Prior CMIRD experiment](../../experiments/cmird/README.md)

The summary records aggregated counts, settings and SHA-256 hashes of local full reports and checkpoints. Full reports, trained weights and dataset images live under ignored `runs/` and are not included in the repository, so this summary alone cannot independently replay or audit the detections. The linked experiment instructions describe obtaining the data and running the pipeline. MPS operations reported nondeterminism, so a repeated run is not guaranteed to be bitwise identical.

[CMIRD](https://www.kaggle.com/datasets/ammanaveen/custom-multitask-indian-road-dataset-cmird) is listed as CC BY-NC-SA 4.0 by the dataset publisher. [Dataset paper](https://doi.org/10.1038/s41598-026-60419-8). The separate BharatPotHole source and its terms are documented in the [Bharat experiment](../../experiments/bharatpothole/README.md). Check dataset and model terms before redistribution or commercial use.
