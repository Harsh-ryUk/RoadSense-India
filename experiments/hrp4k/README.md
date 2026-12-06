# HRP4K video-partitioned experiment

This is a small CPU research trial. It does not activate a model in the driving
pipeline. Run from the repository root using `.venv-publication`.

[HRP4K](https://doi.org/10.5281/zenodo.17522874) consists of vehicle-mounted,
forward-facing frames with human-reviewed pothole boxes. The authors report
splitting by source video before assigning frames to train, validation and
test. The distributed image filenames are numeric and do not expose original
video IDs, so we cannot independently audit individual drive assignments.
The current ZIP index contains only 2,286 of 4,203 declared train images;
validation and test each contain all 900 declared images. The archive contains
frames, not the source video files, and it does not annotate road patches.

`prepare.py` uses HTTP byte ranges to fetch fixed archive-order blocks from the
published partitions: 150 train, 60 validation and 100 test images. Sampling
positions are fixed in source; the per-image ZIP CRC is checked and each SHA-256
is recorded in `runs/hrp4k-trial/manifest.json`. This does not verify the full
archive checksum. The model starts from the earlier Attain-trained checkpoint,
which itself used patch-labeled data without verified drive IDs; only the newly
added HRP4K frames have the publisher's video-level split. The model continues
to predict one class: pothole.

The separate human-annotated [SVRDD](https://doi.org/10.5281/zenodo.10100129)
patch-only sample has 50 street-view images, ten per Beijing district, chosen
by archive order from a third-party packaged test ZIP, with 99 patch boxes. It
is not dashcam video and has no verified drive grouping. Its source calls out
Baidu Maps terms in addition to the dataset's CC BY 4.0 license.

```bash
.venv-publication/bin/python experiments/hrp4k/prepare.py
# Download SVRDD metadata.jsonl to runs/hrp4k-trial/svrdd-metadata.jsonl first.
.venv-publication/bin/python experiments/hrp4k/get_patches.py
.venv-publication/bin/python experiments/hrp4k/train.py
.venv-publication/bin/python experiments/hrp4k/evaluate.py
```

See `docs/POTHOLE_EXPERIMENT.md` for methods, results and limitations. Models,
media, reports and downloaded data are under ignored `runs/`.
