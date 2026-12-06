# CMIRD pothole experiment

This uses version 1 of [CMIRD](https://www.kaggle.com/datasets/ammanaveen/custom-multitask-indian-road-dataset-cmird), whose Kaggle metadata states CC BY-NC-SA 4.0. The [dataset paper](https://doi.org/10.1038/s41598-026-60419-8) reports dashcam footage from Thiruvananthapuram and Nagercoil. Non-commercial and share-alike conditions matter for reuse. The archive SHA-256 is recorded in `runs/cmird/manifest.json`.

CMIRD labels class 4 as pothole; other labeled classes include cracks, manholes and waterlogging. `prepare.py` reads only detection labels and maps potholes to the single-class detector. Other classes remain background examples. It checks ZIP CRC, removes exact duplicate images, excludes conflicting duplicate annotations, reserves filename group `video_23` for testing and `video_05` for validation, and selects up to 400 positive and 400 negative training frames by round-robin over other groups. Groups reflect file names and are not independently verified as distinct drives. The `vlcsnap` dates are file timestamps, not proof of source location. Some of those images show European-style road scenes, so `train.py` excludes all vlcsnap groups for this India-focused experiment. The resulting CMIRD training selection contains 148 labeled-positive and 369 labeled-negative numbered-video frames. No original video is reconstructed from these frames.

At perceptual-hash distance <=4, CMIRD training is compared against the held-out CMIRD groups and every fifth frame from the independent IDS-JODHA clear preview; CMIRD holdouts are compared against prior Bharat training images. Further cross-checks against previous recovery/HRP training and earlier validation/test images are recorded in `runs/cmird/crosscheck.json`; Jodhpur against previous training is in `runs/cmird/jodhpur-crosscheck.json`. These checks do not rule out all related scenes or data leakage. Multiple nearby frames in a video group can show the same pothole, so frame-box counts are not independent potholes.

The candidate starts from the previous Bharat checkpoint and replays its training selection along with CMIRD. The validation mix contains prior validation frames and the separate CMIRD validation group. The best checkpoint is selected on mixed validation performance; test results are not used for selection. Comparisons combine the same HRP checkpoint with either the prior Bharat checkpoint or the CMIRD candidate. No project default is changed.

After training, `calibrate.py` evaluates the CMIRD validation group at several fixed thresholds, both with the candidate alone and with the HRP ensemble. It selects the option with the fewest unmatched predictions among those matching at least as many validation boxes as the prior ensemble at 0.10, provided at least one box is matched. The test report includes both the like-for-like 0.10 comparison and the validation-selected operating point. This selection uses the same validation group as training checkpoint selection, so its operating point may overfit; the separate test group is essential.

The additional qualitative video check uses the 10-second [IDS-JODHA](https://shaaashvat.github.io/ids-jodha/) clear-road preview from IIT Jodhpur, already present locally, with source metadata at `runs/internet_dashcam_20261004/provenance.json`. It is geographically separate from the two cities reported for CMIRD, but exact independence from every earlier training source is not established. It has no pothole ground truth. Every fifth frame is processed and displayed at 5 fps, preserving its nominal duration but not the original frame rate. Alert counts on this video are not accuracy or false-positive measurements.

## Observed results

The four-epoch CPU run selected epoch 3 by mixed validation score. On the 185-frame CMIRD validation group, the prior ensemble matched 0 of 55 labeled boxes with 5 unmatched predictions at confidence 0.10; the candidate ensemble matched 0 with 3 unmatched. No tested operating point had even one matched box, so no calibrated setting was selected.

| Set, 0.10 confidence, IoU 0.5 | Labeled boxes | Matched before → after | Unmatched predictions before → after |
| --- | ---: | ---: | ---: |
| CMIRD `video_23`, 192 frames | 104 | 2 → 2 | 109 → 71 |
| Previously inspected Bharat date, 373 frames | 208 | 8 → 9 | 45 → 40 |

For the CMIRD frames with no pothole label, 39 → 26 frames had at least one alert. An unmatched prediction is not necessarily a verified false alert; the underlying label may be missing or approximate. At confidence 0.25, CMIRD matches were 1 → 0 and unmatched predictions were 8 → 5. Recall is extremely low and a higher threshold lost the only matched box, so the candidate is not recommended as a default. On the unlabeled 50-frame sampled Jodhpur preview, neither version produced an alert. The video cannot establish whether potholes were present or missed. `cmird-test-slideshow-h264.mp4` shows the held-out CMIRD images in filename order at an artificial 4 fps, and `jodhpur-before-after-h264.mp4` shows the separate Jodhpur preview sampled at 5 fps. Both are local under `runs/cmird/`.

CMIRD calibration, held-out evaluation, and Jodhpur inference ran on MPS after GPU access was made available outside the sandbox. The previously recorded Bharat baseline and its regression check used CPU inference. The six existing pothole video tests passed, and the new scripts compiled successfully.

Run from the repo root with the archive at `runs/cmird/cmird-v1.zip`:

```sh
.venv-publication/bin/python experiments/cmird/prepare.py
.venv-publication/bin/python experiments/cmird/train.py
.venv-publication/bin/python experiments/cmird/calibrate.py
.venv-publication/bin/python experiments/cmird/evaluate.py
.venv-publication/bin/python experiments/cmird/render_samples.py
.venv-publication/bin/python experiments/cmird/compare_video.py
```

For a future training run on a Mac where `torch.backends.mps.is_available()` is true, set `CMIRD_DEVICE=mps` before the training command. The same variable selects MPS for calibration and evaluation. Existing run directories are retained; Ultralytics creates an incremented training directory for a new run, so update the checkpoint path in the later scripts when evaluating a subsequent run.

Training artifacts are local and ignored under `runs/cmird`. Test labels are the dataset authors' labels, not newly human-reviewed by this project; missing or disputed labels can make unmatched predictions look like false alerts. This experiment does not establish readiness for driving decisions.
