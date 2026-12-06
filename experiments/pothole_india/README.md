# India pothole detector experiments

These scripts reproduce a local research experiment; they do not modify the ADAS
pipeline or make driving decisions. Run from the repository root. They depend on
the local checkpoints and datasets documented in `docs/POTHOLE_EXPERIMENT.md`.
The scripts use the existing `.venv-publication` environment with Ultralytics,
OpenCV and PyTorch, and write models and reports under ignored `runs/`.

The India source is [RDD2022](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).
Place its India portion at `runs/rdd2022-india/raw/India/`. The source's official
training portion contains 7,706 labeled India images. Its separate test portion
has no public labels. `prepare.py` converts D40 boxes to one-class YOLO format,
keeps other road damage as background, makes filename-block splits with seed 42,
and takes up to 700 positive and 700 negative images for training and 140 of
each for validation and testing. Filename blocks are not verified drive IDs.

```bash
.venv-publication/bin/python experiments/pothole_india/prepare.py
.venv-publication/bin/python experiments/pothole_india/train.py
.venv-publication/bin/python experiments/pothole_india/train_mixed.py
```

Both models start from the earlier wet/dry Kent checkpoint. The mixed run also
uses the Kent training and validation sets. It requires those files and the
previous checkpoint under `runs/kent-potholes/`. `exist_ok=False` may create a
numbered training directory on repeated runs; the comparison scripts expect the
paths of the original run. Evaluation and video scripts expect the artifacts
shown in `docs/POTHOLE_EXPERIMENT.md`. Source video and image rights belong to
their respective owners; the files are local research artifacts.

The [Genova Road Damage dataset](https://huggingface.co/datasets/STAM/genova-road-damage)
provides AI-proposed and AI-reviewed annotations for frames from two different
public driving videos. Its labels are provisional and some were proposed by a
model trained on RDD. `get_genova.py` expects its `instances_all.json` in
`runs/rdd2022-india/genova_annotations.json`, then fetches all frames with D40
annotations; it does not provide a representative sample of negative frames.
The comparison reports match boxes greedily at IoU 0.5 using 0.25 confidence,
416-pixel input, and 0.7 NMS IoU. They do not establish real-world driving safety
or unique-pothole recall. The separate video comparison displays sampled model
predictions without asserting they are ground truth.
