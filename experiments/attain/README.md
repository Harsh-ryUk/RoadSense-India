# Human-annotated pothole and patch experiment

Run these research scripts from the repository root. They use the project’s
`.venv-publication` Python environment and store artifacts under ignored `runs/`.
They do not activate the model in the driving pipeline.

The [Attain dataset](https://data.mendeley.com/datasets/nykrzdm74f/1),
DOI 10.17632/nykrzdm74f.1, contains vehicle-windshield video frames annotated
by pavement engineers. This experiment uses WS versions 1 and 2 and preserves
their source label paths and boxes in `runs/attain-human/manifest.json`. The
single-class model learns potholes, using patch-labeled images without
potholes as hard negatives. It does not output a patch class. WS v1 contains
both box and polygon rows; polygons are converted to bounding rectangles.
WS v2 uses VOC XML. Patch labels are retained for evaluation, not written as
pothole training labels. Unrelated types are treated as background.

Place the publisher's dataset ZIP at `runs/attain-human/attain.zip` and extract
it safely into `runs/attain-human/raw`, then run:

```bash
.venv-publication/bin/python experiments/attain/prepare.py
.venv-publication/bin/python experiments/attain/train.py
```

The preparation script splits connected filename blocks of 25 and images
whose perceptual-hash distance is at most four. The dataset does not preserve
verified recording IDs, so this split is not guaranteed independent by drive.
The mixed validation set selects the checkpoint; it includes previous Kent and
India validation images. This training starts from the prior mixed checkpoint
and requires the previous datasets and weights. The generated train file list
and selection manifest identify the exact images used.

For the independent check, acquire [Road Damage Dataset: Potholes, Cracks and
Manholes](https://doi.org/10.5281/zenodo.17834373), a separately collected,
human-annotated set. Extract its `data/images` and `data/labels` under
`runs/attain-human/independent/` and run:

```bash
.venv-publication/bin/python experiments/attain/evaluate.py
.venv-publication/bin/python experiments/attain/compare_video.py
```

The external test contains all images named `vlcsnap*`, which the source paper
identifies as frames captured using a GoPro. Original recordings and verified
drive IDs are not supplied. Its labels provide potholes and manholes, not
patches. The local Attain validation supplies the patch check. The comparison
video uses an earlier, separately sourced Genoa clip and its labels are not
human-reviewed; it is illustrative only.
