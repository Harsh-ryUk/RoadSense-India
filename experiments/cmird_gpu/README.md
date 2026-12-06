# CMIRD M5 pothole experiment

The purpose is to improve detection of Indian potholes after the earlier CMIRD experiment missed 102 of 104 labeled boxes on the 192-frame `video_23` test group at IoU 0.5 and confidence 0.10. The groups come from CMIRD, whose Kaggle metadata states CC BY-NC-SA 4.0. The frames are not verified independent physical potholes; repeated frames can contain the same site. The test group has already been inspected in previous work and is therefore a reused test, not a fresh final validation set. Video group names do not prove independent drives.

The previous run used only 148 distinct numbered-video pothole-positive frames from CMIRD, mixed them with 1,460 previous frames, froze the first ten layers, trained at 640 px for four epochs and used a small learning rate. CMIRD `video_23` labels tend to be taller in normalized coordinates than those in the available training groups. On the prior test, 94 of 104 annotated boxes had no overlapping 0.10-confidence prediction at all; lowering the threshold to 0.05 still left 81 with no overlap. This indicates more than a simple confidence-threshold problem. CMIRD label completeness and visual ambiguity also limit conclusions about unmatched detections.

PyTorch reports that some MPS operations used in this run have no deterministic implementation. A fixed seed therefore does not guarantee bitwise reproducibility on this device.

This run uses the same 148 positive numbered-video CMIRD training frames, represented four times for stochastic augmentation, plus 369 CMIRD negative frames and a deterministic sample of 700 earlier training images. The four copies are hardlinks, not independent examples. Video group `video_05` is validation, and `video_23` remains excluded from training and validation. The vlcsnap groups have uncertain provenance and remain excluded. Previous deduplication, perceptual-hash checks and source limitations are documented in `experiments/cmird/README.md`. Training starts from the previous CMIRD checkpoint, unfreezes the model and uses 960 px, AdamW at 0.0002 initial learning rate, batch 4, stochastic augmentation, up to 15 epochs and validation-based early stopping. GPU use is MPS, with PyTorch CPU fallback enabled for unsupported operations. The validation-selected best checkpoint is used for the fixed test comparisons; test results do not select the checkpoint or operating threshold.

Of the 369 CMIRD frames without a pothole label, 141 have a crack label, 55 have a manhole label, 9 have a speed-bump label, and 149 have a waterlogging label. Categories can overlap. These offer potential confusing-background examples, but an absent pothole annotation does not guarantee that no pothole is present.

Run from the repository root after the earlier CMIRD experiment is prepared, in an environment that exposes MPS:

```sh
CMIRD_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-publication/bin/python experiments/cmird_gpu/train.py
CMIRD_DEVICE=mps PYTORCH_ENABLE_MPS_FALLBACK=1 .venv-publication/bin/python experiments/cmird_gpu/evaluate.py
.venv-publication/bin/python experiments/cmird_gpu/render.py
```

`evaluate.py` compares the previous CMIRD ensemble and new candidate ensemble at the same pre-existing confidence 0.10 and IoU 0.5. Both use the same HRP checkpoint and 960-pixel inference; only the other checkpoint changes. It also records results at 0.05, and chooses a candidate confidence threshold using validation F1 from a fixed grid before test inference. The earlier Bharat date split is rechecked as a regression test; it too has already been examined, and it cannot establish independent generalization. The rendered comparison is sampled CMIRD images at artificial 4 fps, not an original continuous video. Results, source image manifest, checkpoints and videos are stored in ignored `runs/cmird-gpu/`.

## Observed results

All 15 epochs completed on MPS. Epoch 15 achieved the best validation fitness, with mAP50 0.069 and mAP50–95 0.028 on the 185-frame CMIRD validation group. The validation-only F1 selection chose confidence 0.075. PyTorch reported nondeterministic MPS operations; CPU fallback was permitted for unsupported operations.

| Reused frame set, IoU 0.5, confidence 0.10 | Labeled boxes | Matched before → after | Unmatched predictions before → after |
| --- | ---: | ---: | ---: |
| CMIRD `video_23`, 192 frames | 104 | 2 → 3 | 71 → 142 |
| Bharat held-out date, 373 frames | 208 | 9 → 14 | 40 → 60 |

CMIRD frames with no pothole label but at least one alert increased from 26 to 47. At the validation-selected candidate threshold of 0.075, the candidate matched 4 of 104 boxes with 230 unmatched predictions. At the looser IoU 0.25 and confidence 0.10, matched labels were 5 → 8; this is a localization diagnostic, not the primary detection metric. These are frame-box counts rather than independent pothole counts, and unmatched predictions can include missing or imprecise labels. The candidate's modest increase in matches comes with substantially more alerts, and recall remains very low, so it should not replace the existing model. Six existing pothole video tests passed; the comparison scripts were compiled and the visual output was checked.
