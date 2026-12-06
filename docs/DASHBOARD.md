# Present the RoadSense workbench

A local browser dashboard for showing the complete road-perception pipeline: recorded video playback, actual uploaded-video processing, matched input/output frames, frame telemetry, stage explanations and downloadable run reports.

This is a **local presentation tool**, not a public upload service or a vehicle-control product. The page updates during processing; this does not establish real-time camera inference. Published accuracy and historical T4 results are displayed separately from current-run statistics.

## Start the dashboard

From the repository root, start the bundled recorded demo with Python 3:

```bash
python3 scripts/serve_dashboard.py
```

Open **http://127.0.0.1:8877/**. The server binds only to loopback. Use the displayed IP URL rather than `localhost` because Host checks are intentional.

The bundled input and output start in **Recorded demo** mode; select **Play demo**. No frontend build, Node installation, cloud API key or model packages are required for playback. The server and saved-evidence panel start without importing model libraries. Actual inference needs the project dependencies and model weights. Fonts use local font stacks; the dashboard does not fetch CDN scripts or styles.

## Connect a recorded presentation

The default pair comes from the [IDS-JODHA clear-weather preview](../assets/demo/README.md) and a previously processed RoadSense output. It is muted, resized and re-encoded. The output uses a local project checkpoint that is not included in Git; the runtime default uses a different, public pretrained model. The recorded playback is not a speed benchmark or a labeled accuracy test.

To replace the bundled pair, provide matching local videos that you have permission to use:

```bash
python scripts/serve_dashboard.py --source data/samples/road.mp4 --recording runs/presentation/annotated.mp4
```

The source and annotated videos should represent the same timeline and use browser-compatible H.264 MP4. Playback is muted. Play, pause, restart and timeline controls synchronize the pair approximately; there is no claim of frame-exact encoded-video synchronization. Playback pauses when the browser tab is hidden.

Recorded mode deliberately leaves telemetry blank: an arbitrary annotated clip does not provide evidence of current detections, throughput or accuracy. Passing either custom media option disables automatic pairing with bundled media, so an unrelated input cannot be paired with the default output.

## Run the actual pipeline

Install the model runtime first:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-tested.txt
```

1. Select **Run pipeline**.
2. Choose a video no larger than 128 MB, or select **Process demo** when a source was connected at launch.
3. Choose 30, 120 or 300 consecutive frames. Videos may be landscape or portrait, up to 1920×1080 pixel area with neither dimension exceeding 1920.
4. Start processing. The server loads YOLOv8n and SegFormer, then processes every frame in the selected prefix. Initial model downloads may require network access.
5. Watch matching input and annotated JPEG frames, object/track counts, road coverage, simulation actions and stage timings. The browser polls every 500 ms while visible; it can miss intermediate previews when inference is faster than polling. All processed frames remain in the run report.
6. Stop after the current frame, or let the selected prefix finish. Download the JSON report; **Replay run** inspects the saved pairs at 5 presentation FPS, independent of inference speed.

Uploaded content is treated only as video, never as Python, configuration or an executable. Only one job is active at a time. The server assigns filenames, caps jobs at ten per session and rejects new jobs when session storage reaches 1 GiB. Existing private run directories are not automatically deleted.

### Use your fine-tuned checkpoint

```bash
python scripts/serve_dashboard.py --checkpoint runs/drivable_run_stable_20261004/best --source data/samples/road.mp4
```

The `best` directory must contain `config.json`, `preprocessor_config.json` and `model.safetensors`. With this option, the dashboard uses binary road class 1 at 512×512 network input; without it, it identifies the ADE20K pretrained model and uses class 6. Full-frame segmentation is configured; OWLv2 is disabled in both cases. Detection, tracking, signal heuristics, candidate anomalies and simulation rules remain part of the pipeline. The pipeline itself is not modified by the dashboard.

Choose `--device cuda:0` on a local CUDA machine. Default is CPU; MPS is not supported by the existing pipeline. If CUDA is unavailable, the pipeline falls back to CPU and current-run reports identify the actual CPU device. This loopback server is not directly accessible from your laptop when run inside a remote Colab runtime.

## Understand the numbers

| Display | Source | Meaning |
| --- | --- | --- |
| Published IoU, precision and recall | Preserved IDD Lite official-validation report | Binary global pixel metrics across 204 images; not demo-video accuracy |
| Published FPS and p95 comparison | Preserved baseline/optimized T4 reports | Separate historical workload with an earlier checkpoint and its own warmup/repetition protocol |
| Run throughput | Processed frame count divided by summed frame wall time | Decode + synchronized pipeline + JPEG resize/write; first-frame warmup included |
| Frame wall time | Timer around a single decoded/processed/saved frame | Excludes model loading, browser/network delivery, polling and report export |
| Stage timings | Existing pipeline stage profiler | Components of inference/rendering, not decode or preview I/O |
| Saved-run replay | Actual captured frame pairs and JSON records | 5 FPS presentation speed is not inference throughput |

No unlabelled-video IoU, object accuracy, pothole precision or tracking score is generated. Every new report records input/configuration hashes and the supplied checkpoint weight hash, consecutive source-frame indices, model identity, dimensions, initialization time, wall times and stage values. The UI’s “road coverage” is predicted pixel coverage, not accuracy.

## Give a two-minute presentation

Start with the muted recorded clip to explain detections, road masks and track IDs. Open the stage explanations. Then process a 30-frame upload to demonstrate genuine inference and downloadable evidence. Finish with the measured-evidence panel, identifying which dataset and hardware each metric describes.

## Troubleshoot

| Problem | Action |
| --- | --- |
| Empty recorded panels | Supply existing local `--source` and `--recording` paths, or upload in Run pipeline |
| Models loading slowly | Allow initial weight downloads; later runs reuse the model cache |
| Browser cannot play a recording | Supply an H.264 MP4; JPEG previews from actual inference do not require browser video decoding |
| Upload rejected | Check the 128 MB limit, selected frame limit, video dimensions and whether another job is active |
| Processing failed | Inspect `error.txt` inside the private job directory; confirm dependencies, model access and checkpoint files |
| Session storage exhausted | Stop the server and launch with a new `--storage runs/dashboard-next` directory; preserve needed reports first |
| Port already used | Choose an unprivileged port with `--port 8878` and open the printed URL |

## Verification

```bash
python -m pytest tests/test_dashboard.py -q
python scripts/check_project_docs.py
```

Tests exercise actual HTTP routes, same-origin session checks, Host validation, uploads, job exclusivity, cancellation, range requests, file allowlists, evidence sourcing and frame/report accounting. Synthetic video and pipeline fixtures test contracts, not model accuracy. Actual model inference is verified separately on a local clip and retained privately under `runs/dashboard/`; it does not replace the published T4 benchmark or IDD Lite accuracy evaluation.
