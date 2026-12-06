# India-focused pothole recovery experiment

All commands run from the repository root, using `.venv-publication`. Data and
checkpoints live under ignored `runs/` and are not included in Git. This is an
experimental detector, not a driving decision system.

`diagnose.py` compares the earlier Attain checkpoint and the later HRP4K-only
retrain on India and HRP4K validation images. `train.py` starts again from the
earlier Attain checkpoint using 180 positive and 120 negative Indian RDD2022
frames, 150 HRP4K train frames, and 60 Attain patch-only frames. It freezes the
first ten layers, disables mosaic and high-bias warm-up, and trains for four
epochs at 960 pixels. The `selection.json` and `train.txt` files record the
actual sample. Existing source splits have the limitations in
`docs/POTHOLE_EXPERIMENT.md`.

`validate.py` evaluates candidate confidence thresholds on 100 Indian, 60
HRP4K and 20 patch-only validation images. It selects the threshold with the
most matched potholes subject to precision >= 0.25 and at most four patch-image
alerts, falling back to 0.25. `ensemble_validation.py` and
`select_ensemble.py` compare two-model combinations on those validation
predictions; the chosen pair is HRP4K-only + India recovery, confidence 0.10
for both. Duplicate boxes are merged at IoU 0.7. The tiled validation experiment
was not used because it increased false positives without raising HRP4K recall
at 0.10.

`prepare_india_check.py` chooses 100 previously unused RDD2022 India frames
from the existing numeric test groups, with pHash >6 bits against all previously
selected RDD frames and each other. These groups are not verified drive IDs.
`evaluate.py` evaluates the earlier model, HRP4K-only retrain, India recovery,
and the selected ensemble on the same HRP4K test images, the additional Indian
frames, and the held-out SVRDD patch images. All were previously available or
inspected during development, so the combined result is exploratory. The 50
patch-only images are street views, not drive-grouped dashcam footage.

```bash
.venv-publication/bin/python experiments/india_recovery/diagnose.py
.venv-publication/bin/python experiments/india_recovery/prepare_india_check.py
.venv-publication/bin/python experiments/india_recovery/train.py
.venv-publication/bin/python experiments/india_recovery/validate.py
.venv-publication/bin/python experiments/india_recovery/select_ensemble.py
.venv-publication/bin/python experiments/india_recovery/evaluate.py
```

Run the experimental ensemble on a local video:

```bash
.venv-publication/bin/python scripts/run_pothole_detector.py \
  --weights runs/hrp4k-trial/training/weights/best.pt \
  --ensemble-weights runs/india-recovery/training/weights/best.pt \
  --confidence 0.10 --image-size 960 --device cpu \
  --source video.mp4 --output runs/india-recovery/result.mp4
```

The runner validates every checkpoint's class, removes duplicate detections,
and records hashes for all checkpoints. Two models require more computation.
Do not interpret candidates as confirmed potholes.
