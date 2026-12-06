# Run the IDD Lite fine-tuned model

Use the selected epoch-36 SegFormer-B0 checkpoint with the complete RoadSense
pipeline. **The weights are not publicly hosted or included in Git.** You need
the original exported `best/` directory before setup can succeed. No new training
is necessary. The existing ADE20K CPU profile remains available separately.

## Install the runtime

Run commands from the repository root. Python 3.10 and 3.11 are the CI targets;
this setup was also exercised locally on Python 3.12. Use Python 3.11 for the
documented environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -c constraints-tested.txt
```

The constraints record tested direct runtime versions; they are not a complete
platform lock. On a CUDA machine, install a compatible CUDA-enabled PyTorch build
for your GPU/driver and retain the declared Torch/Torchvision versions. Use
`--device cpu` initially. CUDA performance has not been remeasured for this
checkpoint by these setup commands.

## Install the checkpoint

The completed experiment's exported folder is
`runs/drivable_run_stable_20261004/best`. If you transferred the export elsewhere,
pass that directory to `--checkpoint`. It must contain these unmodified files:

```text
best/
  config.json
  model.safetensors
  preprocessor_config.json
```

```bash
python scripts/setup_finetuned_model.py --checkpoint runs/drivable_run_stable_20261004/best
python scripts/setup_finetuned_model.py --check
```

Setup compares all three SHA-256 hashes with
[`configs/idd_finetuned.yaml`](../configs/idd_finetuned.yaml), matching the
[published evaluation report](../benchmarks/idd_lite_finetuned_20261004/official_val_result.json).
The selected weights hash is:

```text
1cf44872753e3231540324da9871d598d0687b0be43d2126026e560cbb3061d1
```

Only the three inference files are copied into
`runs/models/idd-lite-segformer-b0/`, which Git ignores. The original export is
preserved. Installation verifies the staged copy before exposing it at the final
path. Repeating setup with the same files is a no-op; an existing damaged or
different installation causes an error and is never overwritten. Move that
directory aside for inspection before reinstalling.

`--check` only reads files and hashes. It does not load Torch, contact a model
service, or run inference. The helper itself requires PyYAML from the runtime
requirements. A fresh clone without access to the private checkpoint cannot use
this profile; use `configs/cpu.yaml` for the publicly downloadable baseline.

## Check real inference

```bash
python scripts/setup_finetuned_model.py --check --smoke-test
```

This loads the real local SegFormer and the road-user YOLO model, processes one
generated 640×360 frame through the complete pipeline, and prints a JSON result.
Expect `status: verified`, `smoke_test.status: passed`, `model_labels: 2`,
`road_class_ids: [1]` and `output_shape: [360, 640, 3]`. Either `observed` or
`unknown` is valid on a generated frame; this is no accuracy measurement.

YOLOv8n downloads on first use if `yolov8n.pt` is not present. SegFormer is loaded
strictly locally and never falls back to ADE20K. To check with networking disabled
after YOLO has been cached:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/setup_finetuned_model.py --check --smoke-test
```

The environment flags disable Hugging Face access; they do not control
Ultralytics downloads. Keep `yolov8n.pt` in the repository root for offline use.

## Process a video

Supply an existing video as `--source`:

```bash
python -m src.adas_pipeline_l4 --config configs/idd_finetuned.yaml --source video.mp4 --device cpu --headless --output runs/idd_finetuned_result.mp4
```

Use `--device cuda:0` on a CUDA machine. The pipeline's existing device policy can
fall back to CPU if CUDA is unavailable; inspect the startup log. The smoke-test
JSON identifies the actual device.

The current video profile uses these segmentation settings.

| Setting | Value |
|---|---|
| Checkpoint | Epoch 36, selected on internal development images |
| Model labels | 0 = non-drivable, 1 = drivable |
| Network input | 512×512 RGB with the saved processor normalization |
| Road IDs | `[1]`, not ADE20K's `[6]` |
| Frame crop | Full frame, `[0, 0, 1, 1]` |
| Top exclusion | 0 |
| Minimum road coverage | 0.02 |
| Road regions | Keep the largest qualifying region plus bottom-edge components individually covering at least 2% of the crop |
| OWLv2 | Disabled |

Checkpoint paths are relative to the YAML file, not the shell's current
directory. The pipeline verifies the files before constructing YOLO or SegFormer.
Run the video command from the repository root so the YOLO weights and your
relative video/output paths resolve as expected.

## Evaluate or benchmark the same profile

For the original published postprocessing, use a local profile copy with
`segmentation.keep_bottom_components: false` and the absolute installed checkpoint
path. Configs omitting this option also use the original largest-region rule.

Use a frozen labelled manifest with local image/mask files, prepared following
the [accuracy guide](ACCURACY_EVALUATION.md). A manifest of hashes alone cannot
reproduce inference without the corresponding dataset pixels.

```bash
python -m pip install -r requirements-eval.txt
python scripts/evaluate_accuracy.py --config configs/idd_finetuned.yaml --manifest runs/idd_lite_validation_20261001/manifest.json --device cpu --output runs/idd_finetuned_accuracy.json
```

For an independent test, follow the [freeze-and-review workflow](INDEPENDENT_ROAD_TEST.md).
That preparation tool copies configuration bytes verbatim. First make a private
config copy under `runs/` and set `segmentation.model_name` to the absolute
installed checkpoint path printed by `--check`; retain every other segmentation
setting and hash. Pass that copy to preparation, since its absolute checkpoint
path remains valid when the config is copied into the annotation package. Freeze
it before prediction; do not substitute a new config into an already frozen test
with a different configuration hash.

Benchmark a sufficiently long video with the same checkpoint and full-frame
settings. The command below needs at least 120 decoded frames:

```bash
python scripts/benchmark_pipeline.py --profile configured --config configs/idd_finetuned.yaml --source video.mp4 --device cpu --native-resolution --warmup 20 --frames 100 --repeats 3 --output runs/idd_finetuned_benchmark/result.json
```

The `configured` profile keeps the model choices; other profiles deliberately
change network size and OWLv2 settings. Local checkpoint paths are resolved before
the benchmark writes its temporary configuration. New measurements belong in new
reports. The published 92.26% IoU is an IDD Lite component evaluation, and the
historical 11.05 FPS used a different checkpoint. Running this setup establishes
neither new-road accuracy nor a new performance claim. Scene-conditioned
preprocessing in the complete pipeline also differs from the evaluator's fixed
`Normal` preprocessing.

## Troubleshoot setup

| Error | Action |
|---|---|
| Missing checkpoint file | Supply the original exported `best/` folder, including both JSON files. A fresh Git clone has no weights. |
| SHA-256 mismatch | Recover the unchanged selected epoch-36 files; do not edit hashes to accept unknown weights. |
| Existing damaged installation | Move `runs/models/idd-lite-segformer-b0/` aside, then rerun setup. |
| Missing PyYAML/Torch/Transformers | Activate the runtime environment and install the requirements above. |
| YOLO tries to download | Put cached `yolov8n.pt` in the repository root, or permit its initial download. |
| Need a different local storage location | Copy the YAML under ignored `runs/`, set `segmentation.model_name` relative to that copy or to an absolute path, and pass `--config` to setup and runtime. Preserve the hashes and segmentation settings. |

## Run regression checks

```bash
python -m pip install -r requirements-dev.txt -r requirements-eval.txt
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
ruff check --select E9,F63,F7,F82 src scripts tests
python scripts/check_project_docs.py
```

The automated setup tests use generated fixture weight bytes with public
metadata. They verify missing/corrupt files, failed installation cleanup,
non-overwriting repeat setup, config-relative paths, the command line, offline
loader arguments and evaluator integration without private weights or downloads.
Real private-weight inference is the separate smoke-test command above.

### Verification on 2 December 2026

The existing macOS ARM64 Python 3.12 environment passed all **263 tests**, the
fatal-error Ruff rules, compilation, local documentation links and notebook syntax
checks. This environment used Torch 2.14.1, Transformers 4.57.6, Ultralytics
8.4.173 and NumPy 2.5.3; this verification did not reinstall the historical pinned
environment or exercise CUDA.

The original largest-region version of the profile also passed real CPU inference, a six-frame video read/process/
write/decode check, and a four-frame configured benchmark smoke run. A complete
CPU evaluation on the same 204 official IDD Lite validation pairs reproduced all
published global pixel counts exactly: **92.2577% IoU, 97.4707% precision and
94.5205% recall**. Checkpoint hashes and image/mask identities matched the original
report. This repeats official validation; it is not the pending independent road
test. Original evidence was preserved. Local reports and video fixtures are kept
under ignored `runs/finetuned_setup_verification_20261202/`.
