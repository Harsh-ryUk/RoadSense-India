# RoadSense India

### A computer-vision workbench for Indian road scenes

A personal computer-vision project combining **road-user detection, drivable-area
segmentation, multi-object tracking and simulation rules**. RoadSense India brings
these components together in a local video workbench, with reproducible experiments
that measure accuracy, profile performance and expose failure cases.

[![Tests](https://github.com/Harsh-ryUk/RoadSense-India/actions/workflows/ci.yml/badge.svg)](https://github.com/Harsh-ryUk/RoadSense-India/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harsh-ryUk/RoadSense-India/blob/main/notebooks/colab_drivable_training.ipynb)

[Accuracy evidence](benchmarks/idd_lite_finetuned_20261004/README.md) ·
[T4 video benchmark](benchmarks/colab_t4_video_20261001/README.md) ·
[Pothole experiment](benchmarks/cmird_pothole_20261206/README.md) ·
[Project summary](docs/PROJECT_SUMMARY.md) · [Model card](docs/MODEL_CARD.md)

> Research and simulation prototype—not a vehicle-control product. Accuracy below is
> binary drivable-area segmentation. The video timing experiment uses an earlier
> checkpoint; it is not the fine-tuned model's measured end-to-end performance.

## See it in action

![Recorded RoadSense output on a Jodhpur road scene](assets/demo/preview.jpg)

The bundled 10-second [recorded preview](assets/demo/jodhpur-recorded.mp4) shows
project output over an [IDS-JODHA](https://shaaashvat.github.io/ids-jodha/)
road scene: green is the predicted drivable region, boxes are detections/tracks,
and the action is a **simulation output**. This is playback of a previously
processed clip, not live inference or an accuracy measurement.

To view the input and output side by side, run from the repository root:

```bash
python3 scripts/serve_dashboard.py
```

Open **http://127.0.0.1:8877/** and select **Play demo**. Recorded playback uses
only Python's standard library; it does not require the private checkpoint or
model downloads. The server runs locally until you stop it with `Ctrl+C`.

To run actual inference, install the dependencies below, select **Run pipeline**
and choose **Process demo** or upload a video. By default this uses publicly
downloadable pretrained YOLOv8n and ADE20K SegFormer weights, not the private
IDD Lite fine-tuned checkpoint; first use requires model downloads. Current-run
telemetry is reported separately from saved research results. [Demo guide](docs/DASHBOARD.md)

## Results at a glance

| Experiment | Measured result | Evaluation scope |
|---|---:|---|
| IDD Lite fine-tuned SegFormer-B0 | **92.26% drivable IoU** | All 204 official validation images, 61 drive folders |
| Same checkpoint and validation run | **97.47% pixel precision / 94.52% recall** | Global binary pixel counts, ignore-aware scoring |
| Improvement over the preserved ADE20K reference | **+12.39 percentage points IoU** | Same validation image/mask identities and label policy; CPU/GPU runs differ |
| T4 moving-video optimization | **6.95 → 11.05 FPS (+59.1%)** | 1,782 measured frames per revision; decode and rendering included |
| Same paired video workload | **207.14 → 132.35 ms p95 latency (−36.1%)** | Three replays, no frame skipping or network-resolution reduction |
| Fine-tuning completion | **50 epochs; selected epoch 36** | Selection on 190 internal development images, not official validation |

The separate experimental pothole detector is not reliable yet: on 192 previously
inspected CMIRD frames, the latest candidate matched **3 of 104 labeled boxes**
at IoU 0.5 versus 2 before, while unmatched predictions rose **71 → 142**. These
are correlated frame-level counts, not independent potholes, and unmatched boxes
are not all confirmed false alarms. [Results and limitations](benchmarks/cmird_pothole_20261206/README.md).

### Drivable-area accuracy

![Official-validation comparison and separate development training curve](benchmarks/idd_lite_finetuned_20261004/comparison.png)

| Global pixel metric | ADE20K reference | IDD Lite fine-tuned |
|---|---:|---:|
| Drivable-area IoU | 79.87% | **92.26%** |
| Precision | 94.93% | **97.47%** |
| Recall | 83.43% | **94.52%** |

The fixed assignment uses **1,213 fit images / 190 internal development images /
204 official validation images**, with drive-folder separation and exact encoded/
decoded-image duplicate checks. Fine-tuning uses a binary head, 512×512 RGB input,
ignore-aware cross entropy plus Dice, AdamW and CUDA FP16 forward passes with
FP32 interpolation/loss. Unsafe AMP updates are skipped without advancing the scheduler.

The target is IDD Lite's **road, parking and drivable fallback** grouping, not
painted lanes. Scores use deployed mask postprocessing at native label resolution;
the training curve uses raw development argmax masks and is a different measurement.
The previously inspected official validation split is not a never-seen final test.
The 95% IoU / 98% precision / 95% recall research targets were **not all reached**.

[Protocol, counts and reproduction](benchmarks/idd_lite_finetuned_20261004/README.md) ·
[Original validation report](benchmarks/idd_lite_finetuned_20261004/official_val_result.json) ·
[50-epoch history](benchmarks/idd_lite_finetuned_20261004/history.json) ·
[Identity/arithmetic audit](benchmarks/idd_lite_finetuned_20261004/audit.json)

### Whole-pipeline profiling

![Paired T4 video throughput, tail latency and processing-stage costs](benchmarks/colab_t4_video_20261001/comparison.png)

The bottleneck was CPU surface filtering: a 61×61 black-hat operation over the full
720×1280 frame. Processing the supported-road bounding region with a 60-pixel halo
reduced its mean cost from **84.75 to 32.19 ms (−62.0%)**. The halo preserves the
morphological operation's input dependencies; image-edge behavior is retained.

All **1,782 paired trace rows** agree on recorded detection/track/anomaly counts,
road coverage/status, traffic signal and rule action. Pixel-equivalence tests use
generated fixtures; traces do not establish full prediction-array equivalence.
OWL was disabled in both video revisions. **11.05 FPS is offline throughput, not
real-time processing of the 59.94 FPS source or a safety qualification.**

[Paired reports, traces and exact source](benchmarks/colab_t4_video_20261001/README.md)

## Architecture

~~~mermaid
flowchart LR
    Frame["Decoded RGB/BGR frame"] --> Detect["YOLOv8 road users"]
    Frame --> Road["SegFormer drivable region"]
    Frame --> Signal["Signal-colour heuristic"]
    Frame --> OWL["Optional OWLv2 prompts"]
    Detect --> Track["Kalman + IoU association"]
    Track --> Surface["Motion / surface candidates"]
    Road --> Surface
    Track --> Rules["Priority simulation rules"]
    Road --> Rules
    Signal --> Rules
    Surface --> Rules
    Rules --> Output["Annotated preview + simulation output"]
    OWL -. "supplemental display only" .-> Output
    Frame --> Timing["Per-frame and per-stage profiler"]
    Timing --> Evidence["CSV traces / JSON reports / hashes"]
~~~

The tracker is SORT-style Kalman/IoU/Hungarian association, without a learned
appearance encoder. OWLv2 is optional supplemental display, not fused into decisions.
Road-mask boundaries are not treated as lane-marking steering targets. An unknown
road mask suppresses default cruise in the simulation rules.

## Open the demo dashboard

```bash
python scripts/serve_dashboard.py
```

Open **http://127.0.0.1:8877/** to upload a road clip and inspect actual pipeline outputs, matching before/after frames, stage timings and simulation actions. Optional local recordings provide instant muted playback; new inference runs export auditable JSON reports. Published validation scores are kept separate from current-run telemetry. This is a loopback-only presentation app, not a public hosting service or a real-time driving guarantee.

[Dashboard setup, checkpoint options and presentation guide](docs/DASHBOARD.md)

## Run a video

Python 3.10–3.11 is the CI target. The historical T4 experiments used Python 3.13.15;
actual package versions are preserved in each report. Weights download on first use.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-tested.txt

# Compact CPU demonstration with detection, segmentation, tracking and rules
python -m src.adas_pipeline_l4 --config configs/cpu.yaml --source video.mp4 --device cpu --headless --output result.mp4
~~~

For a GPU/video-quality run, use `configs/dashcam_quality.yaml` and `--device cuda:0`.
Its ROI was configured for the portrait demo; adjust it for a different camera.
These default profiles use pretrained weights. Do not assume the recorded video
FPS carries over to the fine-tuned model.

### Run the IDD Lite fine-tuned model

The selected checkpoint is retained privately; cloning this repository does not
download it. With the original exported `best/` directory available, run from
the repository root in the environment installed above:

~~~bash
# Verify all three files against the published experiment and install a local copy.
python scripts/setup_finetuned_model.py --checkpoint runs/drivable_run_stable_20261004/best

# Check the installation and exercise real models on a generated frame.
python scripts/setup_finetuned_model.py --check --smoke-test

# Process your video with the binary fine-tuned model, not the ADE20K model.
python -m src.adas_pipeline_l4 --config configs/idd_finetuned.yaml --source video.mp4 --device cpu --headless --output runs/idd_finetuned_result.mp4
~~~

The profile uses **road class 1, 512×512 input and the full frame**, with OWLv2
disabled. Missing or changed checkpoint files fail before model initialization;
there is no pretrained fallback. Use `--device cuda:0` for a CUDA machine.
The smoke test checks execution, not accuracy or throughput.

[Full setup, checkpoint location, evaluation and troubleshooting](docs/FINETUNED_MODEL.md)

## Reproduce an experiment

| Task | Entry point | What it records |
|---|---|---|
| Fine-tune the binary drivable model | [Training guide](docs/DRIVABLE_TRAINING.md), [Colab notebook](notebooks/colab_drivable_training.ipynb) | Frozen splits, epochs, loss, development scores and selected checkpoint hashes |
| Evaluate labelled frames | [Accuracy guide](docs/ACCURACY_EVALUATION.md), `scripts/evaluate_accuracy.py` | All image/mask identities, global confusion counts, model/configuration hashes |
| Benchmark a moving video | `scripts/benchmark_pipeline.py` | Warmup, FPS, p50/p95/p99, stage timings, memory and per-frame traces |
| Audit a saved score | `scripts/audit_accuracy_report.py` | Input identity, pixel accounting, status totals and metric arithmetic; no model inference |
| Prepare independently reviewed road labels | [Annotation studio](docs/ROAD_ANNOTATION_STUDIO.md) | Native polygon masks, review declarations and frozen-input gates |

~~~bash
python -m pip install -r requirements-dev.txt
python scripts/audit_accuracy_report.py --report benchmarks/idd_lite_finetuned_20261004/official_val_result.json --manifest benchmarks/idd_lite_finetuned_20261004/sample_index.json
python scripts/plot_drivable_results.py
python -m pytest -q
ruff check --select E9,F63,F7,F82 src scripts tests
~~~

Training tests need `torch>=2.8` for the public `torch.amp` API. COCO box-metric
tests additionally need `requirements-eval.txt`. Tests use generated fixtures or
preserved records; they do not download models or substitute for new accuracy runs.
CI runs offline on Python 3.10 and 3.11. Published source snapshots identify the
historical measured code even when later evaluation tooling changes.

## Scope and current stopping point

| Capability | Current status |
|---|---|
| Indian drivable-area segmentation | Completed IDD Lite fine-tuning and official-validation evaluation |
| Runtime engineering | Measured M1/T4 sample profiles and paired T4 moving-video optimization |
| Independent dashcam generalization | 40 frames from two new sessions prepared; human masks/review and scores pending |
| Painted lane markings | No integrated, independently validated dedicated model |
| Pothole / road-damage detection | Experimental fine-tuned detector; very low recall and many unmatched predictions on the inspected CMIRD frame group |
| Road-user tracking | Implemented association; no measured MOTA/IDF1 on annotated tracks |
| Vehicle actuation / closed-loop safety | Not demonstrated; rule outputs are for research/simulation |

This portfolio project has measured segmentation and optimization results; it is
not an industry-certified ADAS stack. The pothole experiment is exploratory, and
independent new-road accuracy remains unestablished. Legacy `L4` names are retained for compatibility,
not as evidence of Level 4 autonomy.

## Explore the evidence

[Completed fine-tuning](benchmarks/idd_lite_finetuned_20261004/README.md) ·
[Preserved CPU accuracy reference](benchmarks/idd_lite_cpu_20261001/README.md) ·
[Paired T4 video](benchmarks/colab_t4_video_20261001/README.md) ·
[Historical T4 sample](benchmarks/colab_t4_sample_20260930T202529Z/README.md) ·
[M1 CPU sample](benchmarks/mac_m1_cpu/README.md)

[Architecture details](ARCHITECTURE.md) · [Engineering notes](docs/ENGINEERING.md) ·
[Model card](docs/MODEL_CARD.md) · [Road-quality behavior](docs/ROAD_QUALITY.md) ·
[Future validation](docs/VALIDATION_ROADMAP.md) · [Results protocol](docs/RESULTS.md)

## Attribution

Pretrained models: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
[NVIDIA SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512),
and [Google OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble).
Indian-road labels: [IDD / AutoNUE](https://idd.insaan.iiit.ac.in/) and
[CMIRD](https://www.kaggle.com/datasets/ammanaveen/custom-multitask-indian-road-dataset-cmird).
The bundled sample is derived from [IDS-JODHA](assets/demo/README.md); training
datasets, masks and fine-tuned weights are not included.
Historical sample previews use Ultralytics' bundled `bus.jpg`, not Indian footage.
Model, dependency and dataset licences remain their own.
