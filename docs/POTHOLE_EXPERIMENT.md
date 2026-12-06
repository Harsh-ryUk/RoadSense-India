# Experimental pothole detector

A small, separate YOLOv8n model was trained locally on the
[Pothole Videos dataset](https://data.mendeley.com/datasets/5bwfg4v4cd/3)
(Ihsan, Harjoko and Amrizal, CC BY 4.0). The source uses a downward-facing
camera and provides RGB videos with tracked mask annotations. The new detector
is an experiment: its checkpoint lives under ignored `runs/`, and its predictions
are not connected to RoadSense's simulation decisions.

## Run a video

From the repository root, with the existing runtime environment and the local
trained checkpoint:

```bash
python scripts/run_pothole_detector.py \
  --weights runs/pothole-evaluation/training/weights/best.pt \
  --source video.mp4 --output runs/pothole-output.mp4 --device cpu
```

The command writes the annotated video and a same-named JSON report with frame
boxes, confidences, source hash, checkpoint hash and runtime settings. It fails
if the weights or input video are missing. Its default threshold is 0.25 with
416-pixel network input. Predictions are labeled candidates, not confirmed
potholes. The checkpoint is local and is not included in the repository.

## Training and tests

A deterministic subset of the source's published splits was downloaded by ZIP
byte range. Six frames per clip were sampled at frame indices 0, 8, 16, 24, 32
and 40. The mask threshold was 127 grayscale and each mask was converted to its
enclosing rectangle. The model was initialized from local `yolov8n.pt`, trained
for 20 CPU epochs at 416 pixels, batch size 8 and seed 42. The training sample
contained 24 clips/144 frames. Eight validation clips/48 frames selected the
checkpoint. Eight different test clips/384 consecutive frames were used for the
following comparison. The source dataset already provides its split, although
we have not independently checked geographical or recording-session separation.

At confidence 0.25, a prediction is counted as a match when its bounding box has
IoU at least 0.30 with the annotation's bounding box. The existing contrast
heuristic was tested with the entire frame marked as road to isolate the surface
detector from segmentation. This is a lenient frame-level detection check, not
mAP, a per-pothole recall estimate, or independent dashcam validation.

| Method | Frames with a match | Clips with at least one match |
|---|---:|---:|
| Existing contrast heuristic | 0 / 384 | 0 / 8 |
| Experimental model | 284 / 384 | 7 / 8 |

Frames from one 48-frame clip are highly correlated. Two test clips produced
only two matched frames in total. The model was trained on dry top-down pothole
footage; the small sample does not establish performance on forward-facing
Indian dashcam scenes or water-filled potholes.

A separate 432-frame rainy rural road clip was replayed without ground-truth
pothole annotations. The prior surface heuristic alerted on 103 frames; the
model produced a box on 29 frames. These are counts of frames, not unique
potholes or verified false positives. The model did not reproduce the earlier
surface alert at 0.07 seconds, but at 1.03 seconds it generated two oversized
boxes over a moving windshield wiper and much of the road. This failure is
visible in `runs/pothole-evaluation/rain-model-alert.jpg`.

The local evidence includes `test-results.json`, `rain-results.json`, the
source videos, `train.log`, and paired comparison videos under
`runs/pothole-evaluation/`. The trained checkpoint SHA-256 is
`2dc586202914b7c2440dcb9b737c018427f8a59d947436b6e9d0f67af9a46197`.
The rainy footage is by
[Uday Sai Amicable on Pexels](https://www.pexels.com/video/car-driving-on-wet-road-5211748/).

## Experimental road-support filter

For an exploratory forward-facing video, `scripts/run_pothole_detector.py`
accepts `--road-config configs/idd_finetuned.yaml`. The filter retains a model
box only if at least 40% overlaps an observed road mask. The JSON report records
all rejected boxes and the road status. The video displays the number of
suppressed boxes and flags unknown road masks. The mode is opt-in.

On the 432-frame rainy Pexels video, this removed all 32 model boxes from the
29 frames that produced them, including the oversized wiper boxes. The road
mask was unknown in three frames. The clip has no pothole ground truth, so
this observation does not establish pothole accuracy or the number of correct
rejections.

An independent limitation appeared on the labeled top-down videos. The existing
road segmenter returned unknown for 335 of 384 frames and the 40% filter retained
zero of the model's 284 box matches. A real CLI replay of video 0191 likewise
reported unknown road on all 48 frames and suppressed all 51 model boxes.
Therefore this option cannot be recommended as a reliable pothole detector. In
particular, a missing or inaccurate road mask can hide a real pothole. Use the
unfiltered detector for inspection until a separately labeled forward-facing wet
road test supports the filter. The results are stored under ignored
`runs/pothole-road-support/`.

## Wet- and dry-pothole photo fine-tuning

A second local checkpoint starts from the experimental detector above and
fine-tunes for 10 CPU epochs at 416 pixels, batch 8 and seed 42 on the
[Kent water-filled and dry pothole dataset](https://data.mendeley.com/datasets/tp95cdvgm8/1)
(Dib, Howells and Sirlantzis, CC BY 4.0). Its public SHA-256 archive identity is
`a154cab487415c02269041f674e9e790b6ca61afc1c9ac417e9f1aae3e283a22`.
The dataset supplies 713 labeled still images and two separate dashcam videos.
The downloaded front video appears dry and the archive has no frame annotations
for it. No labeled forward-facing rainy pothole video was found in this search.

The image split grouped matching SHA-256 hashes and perceptual hashes within six
bits before a seeded assignment. It contained 501 training, 107 validation and
105 test images. Two test labels had invalid coordinates and Ultralytics skipped
them, leaving 103 evaluated images with 173 annotated boxes. Train/test geography
and recording-session independence remain unknown. This is a photo test, not a
video test or a measurement of the wet-only subset.

| Metric | Original checkpoint | Fine-tuned checkpoint |
|---|---:|---:|
| Box AP50 on 103 test images | 0.256 | 0.568 |
| Box AP50–95 on the same images | 0.120 | 0.362 |
| Precision at confidence 0.25, IoU 0.50 | 54/180 = 0.300 | 97/149 = 0.651 |
| Recall at confidence 0.25, IoU 0.50 | 54/173 = 0.312 | 97/173 = 0.561 |

The matching code uses confidence-ordered greedy one-to-one bounding-box
matching. AP uses Ultralytics evaluation with minimum confidence 0.001 and NMS
IoU 0.7. Perceptual hashes with distance at most six were grouped; broader
similarity and shared potholes may remain.

The same 432-frame rainy Pexels video was processed at 960×540, input size 416,
confidence 0.25, no road-mask suppression, and otherwise identical detector
settings. The original model emitted 32 boxes in 29 frames and the fine-tuned
model emitted no boxes. The previously seen wiper boxes disappeared. Since the
video has no pothole annotations, the zero-box result cannot establish recall
or prove that other reflections or wipers are handled correctly.

A separate eight-clip top-down test exposed a regression: box matches at IoU
0.30 and confidence 0.25 fell from 284/384 frames in 7/8 clips to 219/384 in
6/8 clips after fine-tuning. Consecutive frames are correlated. The new model
is a research candidate, not a validated replacement.

Local evidence is under ignored `runs/kent-potholes/`, including the split,
training log, checkpoints, held-out metrics, video comparison and per-frame
results. The selected checkpoint SHA-256 is
`66c8bb84c5b77ac13742c77b8a53be3584723760709987f4d87c9d934e502206`.
Run it through the existing standalone video runner:

```bash
python scripts/run_pothole_detector.py \
  --weights runs/kent-potholes/training/weights/best.pt \
  --source video.mp4 --output runs/kent-potholes/predictions.mp4 --device cpu
```

## Forward-facing India experiment

This follow-up uses the India part of [RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547), which contains vehicle-level road images with D40 pothole boxes. These are still images, not a newly annotated continuous video. We selected 1,400 training images (700 with D40 labels), 280 validation images and 280 test images (140 positive in each), using seed 42. Blocks of 100 filename numbers were assigned to a single split to reduce near-neighbor leakage. The numbers are not confirmed drive IDs; drive independence is not established. There are no identical file hashes across splits, but a perceptual-hash check found two validation images within four bits of a training image and eight test images within eight bits. Precision on this deliberately balanced test is not a deployment false-alarm rate.

The separate [Genova Road Damage](https://huggingface.co/datasets/STAM/genova-road-damage) source contains two public dashcam videos and AI-proposed, AI-reviewed annotations. We downloaded all 37 frames with D40 annotations: 38 boxes, of which six have `da_rivedere` status. Their videos were not used for our training, but the labels are not human ground truth; the dataset's proposal model used RDD data. The selected frames are positive-only and some are correlated, so their results are a provisional frame-box check, not video-level accuracy or precision.

All experiments use 416-pixel input, confidence 0.25, NMS IoU 0.7, and one-to-one matching at IoU 0.5, unless explicitly marked otherwise. Fine-tuning and evaluation scripts are in `experiments/pothole_india/`; data, split manifest, images, reports and checkpoints are local under ignored `runs/`.

The starting checkpoint was the earlier Kent photo-tuned model. The first new
checkpoint trained on the selected India images for eight epochs and forgot
much of the Kent set. A second run mixed the 1,400 India training images with
501 Kent training images, and the 280 India validation images with 107 Kent
validation images. It used AdamW, learning rate 0.0002, six CPU epochs and
seed 42; the checkpoint was selected by combined validation performance.

| Held-out comparison, IoU 0.5 | Before | India only | Mixed |
|---|---:|---:|---:|
| India test boxes matched | 2/305 | 39/305 | 39/305 |
| India test precision at 0.25 | 2/32 | 39/77 | 39/69 |
| Kent test boxes matched | 97/173 | 1/173 | 90/173 |
| Kent test precision at 0.25 | 97/149 | 1/4 | 90/122 |
| Genova annotated boxes matched (416 input) | 0/38 | 0/38 | 0/38 |

The India/Kent tests informed the decision to try mixed training, so they are
not untouched tests of the complete experiment-selection process. The mixed
checkpoint retains most but not all earlier Kent recall and is still poor on
separate dashcam data. An exploratory 640-pixel Genova replay matched 0/38
before and 2/38 after mixed training; this size was checked after observing the
416 result and must be verified on new human-labeled drives. A matching image
is `runs/rdd2022-india/mixed-genova-640-comparison-30.jpg`; green is the
provisional source annotation and orange the prediction. The source clip at
[32:02](https://www.youtube.com/watch?v=iLphnlCaYfw&t=1922s) is from a public
Genoa drive, not an Indian road. Detection in a selected example does not
establish that the remaining potholes are detected.

Run the mixed checkpoint on a local video with the standalone runner:

```bash
.venv-publication/bin/python scripts/run_pothole_detector.py \
  --weights runs/rdd2022-india/mixed/training/weights/best.pt \
  --source video.mp4 --output runs/pothole-india-video.mp4 \
  --image-size 640 --device cpu
```

The checkpoint is an experiment under ignored `runs/`, not a production model.

For a visual replay, a ten-second section beginning at 31:57 of the linked
Genoa source was sampled at 10 frames per second and evaluated with 640-pixel
input. The before model produced boxes on 0/100 sampled frames, the mixed model
on 2/100; the published annotated example appears at 5.5 seconds in the local
clip and is detected for one sampled frame. The resulting video is
`runs/rdd2022-india/dashcam-pothole-before-after-h264.mp4`. This section was
selected after inspecting the evaluation result and the video counts are not a
recall measure. A 50-frame smoke test of the standalone runner also completed.
The mixed checkpoint SHA-256 is
`f8e0483074af1dca0de12e49e840b35c86777616d2e9516b55f552f48c543573`.

## Expert-annotated potholes and road-patch negatives

The [Attain dataset](https://data.mendeley.com/datasets/nykrzdm74f/1) consists
of frames from windshield-mounted cameras, annotated by pavement engineers.
The published paper says the cameras were tilted down toward the pavement;
many frames are close pavement views, not conventional forward-facing scenes.
No new human reviews were performed in this workspace. We converted the WS v1
and WS v2 pothole annotations to single-class boxes, retained the original
patch boxes as metadata, and trained on pothole and patch-only images together
with subsets of the prior India and Kent training images. The model does not
classify patches. All 3,312 source image and label files matched publisher
SHA-256 metadata.

The Attain split groups filename blocks of 25 and perceptual-hash matches at
most four bits apart; original recording IDs are unavailable, so this is not a
verified drive split. Training selected 291 pothole-containing images, 167
patch-only images and 100 other images from Attain, plus 800 previous India and
350 Kent training images. Validation used 275 Attain images plus earlier India
and Kent validation sets. Attain validation contains 28 labeled pothole boxes
and 27 labeled patch boxes. No exact images overlap training and validation.
The mixed previous checkpoint was fine-tuned four epochs, AdamW, initial LR
0.0001, image size 416, seed 42, and the best combined validation checkpoint was
selected. The conversion, training, evaluation and replay scripts are in
`experiments/attain/`.

The external evaluation uses the 1,907 `vlcsnap*` GoPro frames from the
[Road Damage Dataset: Potholes, Cracks and Manholes](https://doi.org/10.5281/zenodo.17834373),
whose source paper reports human annotations. No exact image hashes overlap our
training set. The frames may be temporally correlated; the original video files
and verified recording IDs are not supplied. This dataset has manhole labels
but not a patch class. Its polygon labels were converted to their enclosing
boxes. Both models were evaluated at confidence 0.25, network image size 416,
NMS IoU 0.7 and greedy one-to-one match IoU 0.5. Pothole detections overlapping
a labeled lookalike at IoU >= 0.3, with no pothole overlap >= 0.3, are counted
as lookalike predictions; they are counts of predicted boxes, not unique
objects.

| Metric | Previous mixed model | After expert-data training |
|---|---:|---:|
| Independent GoPro pothole boxes matched | 29/1055 | 34/1055 |
| Independent GoPro prediction precision | 29/107 | 34/91 |
| Independent GoPro boxes overlapping labeled manholes | 33 | 25 |
| Attain validation pothole boxes matched | 0/28 | 0/28 |
| Attain validation unmatched pothole predictions | 53 | 23 |
| Attain validation boxes overlapping labeled patches | 0 | 0 |

This is a weak result: most human-labeled potholes are missed, and the patch
comparison does not demonstrate an improvement in patch-specific rejection.
The independently collected test was not used to select the checkpoint, but
consecutive frames are correlated. The previous model and this model both
remain unsuitable for autonomous driving decisions. Reports are in
`runs/attain-human/evaluation.json`; representative before/after images under
`runs/attain-human/` include failures and successes. In the pictures, green
marks source pothole boxes, purple marks patches or manholes, and orange marks
model predictions. Illustrative Genoa video under the same directory uses
AI-reviewed, not human-reviewed, source labels and was selected previously.

A secondary evaluation at 640-pixel input (the setting used for the video
replay) produced 78/1055 versus 82/1055 matched GoPro pothole boxes, 78/319
versus 82/288 prediction precision, and 103 versus 68 predictions overlapping
labeled manholes. Attain validation remained 0/28 potholes matched for both;
there were 78 versus 31 unmatched predictions and no patch-overlap predictions
at IoU 0.3. This extra size was explored after the 416 result, so it is not a
pre-registered independent configuration choice. Its report is
`runs/attain-human/evaluation-640.json`. The displayed Genova video samples
100 frames at 10 fps; the before model emitted candidates on two sampled frames
and the after model on four, which is not a ground-truth accuracy result. The
standalone runner processed 50 test frames successfully and the video runner
unit tests passed (4/4). The checkpoint SHA-256 is
`f9c6c5c5f477a8f668bd1ef50c0ac40ad26a7f8149dc1ce088486e44c2e9732d`.

## Drive-partitioned HRP4K follow-up

[HRP4K](https://doi.org/10.5281/zenodo.17522874) is a forward-facing road
frame collection derived from videos with human-reviewed pothole boxes. The
publisher reports video-level train/validation/test grouping, but the ZIP
reindexes images numerically, so the original video IDs cannot be checked from
the released filenames. The ZIP contains 2,286 of the 4,203 train images
listed in its COCO annotations; all 900 validation and 900 test images are
present. We did not download the entire 8.7 GB archive. Fixed archive-order
blocks, chosen before inference, yielded 150 training, 60 validation and 100
test images; each extracted image passed its ZIP CRC and has a SHA-256 in
`runs/hrp4k-trial/manifest.json`. There are no identical images across the
selected partitions. The full archive checksum could not be checked from
partial downloads. The ZIP contains frames, not continuous source videos.

The starting checkpoint was the earlier Attain-trained model, whose existing
training history included pothole and patch examples from sources without
verified drive IDs. The new run used the 150 HRP4K training frames only,
selected the checkpoint on its 60 HRP4K validation frames, and left the 100
HRP4K test frames untouched until evaluation. Training used five epochs, AdamW,
initial learning rate 0.00005, input size 960, batch 4, seed 42 and no mosaic.
The model remains single-class pothole detection; the new data does not have
patch labels.

A separate human-annotated patch check used 50 [SVRDD](https://doi.org/10.5281/zenodo.10100129)
street-view images from five Beijing districts, selected from a third-party
packaged test ZIP because their labels contain road patches and no potholes.
These are not verified drive-grouped dashcam videos. They contain 99 patch
boxes; source street-view imagery is subject to the publisher's stated Baidu
Maps terms. These images were not used for training or checkpoint selection.

The fixed comparison used confidence 0.25, 960 input, NMS IoU 0.7, and greedy
pothole matching at IoU 0.5. Patch overlaps use IoU >= 0.3:

| Measure | Before | After |
|---|---:|---:|
| HRP4K test pothole boxes matched | 7/114 | 3/114 |
| HRP4K test precision | 7/26 | 3/5 |
| Patch-only SVRDD images with any pothole prediction | 11/50 | 1/50 |
| Predictions overlapping labeled patch boxes | 0 | 0 |

Fewer predictions did not improve recall. The patch-overlap result cannot
support a claim that either model learned to distinguish patches. This is a
small sample and selected frames may be correlated; the source's drive split
cannot be independently verified. The after checkpoint is therefore not a
recommended replacement. `runs/hrp4k-trial/regression-zoom.jpg` is a selected
held-out frame: green is the human pothole label and orange a model prediction.
The full-frame version and reports are adjacent. Scripts and download details
are in `experiments/hrp4k/README.md`. The standalone runner processed 50 frames
and `tests/test_pothole_video.py` passed 4/4 tests.

## India-focused recovery and threshold diagnosis

The HRP4K-only retrain used no Indian replay examples. At confidence 0.25 on
100 Indian validation frames, the earlier model matched 9/110 pothole boxes;
the HRP4K-only retrain matched 0/110. At confidence 0.03 the corresponding
numbers were 45/110 versus 3/110, so lowering the threshold alone did not
restore Indian-road performance. About 60/114 potholes in the 4K held-out
sample are under eight pixels high after 960-pixel resizing. The old fine-tune
also inherited `warmup_bias_lr=0.1` despite requesting `lr0=0.00005`; the
larger bias warm-up and domain shift are plausible contributors, not isolated
causes proven by ablation.

A recovery checkpoint starts from the earlier Attain model and mixes 180
positive plus 120 negative Indian RDD2022 training images, 150 HRP4K training
frames, and 60 Attain patch-only images. It freezes ten early layers and uses
four epochs, AdamW, initial LR 0.00008, no warm-up and no mosaic, 960-pixel
input and seed 42. On India, HRP4K and patch validation sets, the threshold
selection rule was to maximize matched boxes subject to at least 0.25 precision
and at most 4/20 patch-image alerts. The selected confidence was 0.10. A
validation-only 2x2-tile experiment did not improve HRP4K recall at this
threshold and increased false positives; it was not adopted.

A validation-only comparison favored a two-checkpoint ensemble of the HRP4K
specialist and recovery checkpoint at confidence 0.10. Their boxes are merged
with class-agnostic IoU 0.7 NMS. At confidence 0.10 on the same previously
inspected 100 HRP4K test frames, the specialist alone matched 19/114 boxes with
18 unmatched predictions; the ensemble matched 19/114 with 25 unmatched
predictions. At the previous 0.25 threshold, the specialist matched 3/114 with
2 unmatched predictions. The 3-to-19 increase is therefore attributable to the
lower threshold, not an ensemble improvement at a common threshold.

For an India-focused exploratory check, 100 previously unselected RDD2022
India images were sampled from the existing numeric test groups, with pHash
separation greater than six from all previously selected RDD images and from
each other. The groups are not verified drive IDs. At confidence 0.10, the
HRP4K specialist matched 1/116 boxes with 3 unmatched predictions; the ensemble
matched 10/116 with 8 unmatched predictions. The earlier pre-HRP4K model matched
24/116 with 129 unmatched predictions. On 50 separate patch-only street-view
images, the specialist and ensemble alerted on 4 and 6 images respectively, and
both produced one prediction overlapping a labeled patch at IoU >= 0.3.

The original HRP4K test and patch sets had already been inspected during prior
experiments, and RDD grouping is not independently drive verified; these results
are exploratory rather than a fresh independent benchmark. The ensemble remains
experimental, incurs the cost of two model runs, and misses many potholes. Its
optional runner switch is `--ensemble-weights`; it does not replace any default
model. Exact selections, reports, figures and run instructions are in
`runs/india-recovery/` and `experiments/india_recovery/README.md`. The runner
passed 6/6 focused tests and processed both a 50-frame video and a three-frame
Indian-image smoke video. Compression removed the low-confidence detection in a
separate three-frame 4K sample, illustrating sensitivity to video encoding.
