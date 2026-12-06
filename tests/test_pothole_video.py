"""Tests for the opt-in pothole video runner."""
from pathlib import Path
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
import pytest
import torch

from scripts.run_pothole_detector import merge_predictions, run_video


def test_rejects_missing_local_checkpoint_without_download(tmp_path):
    with pytest.raises(FileNotFoundError, match='checkpoint'):
        run_video(tmp_path/'missing.pt', tmp_path/'video.mp4', tmp_path/'out.mp4')


def test_rejects_non_pothole_yolo_model(tmp_path):
    weights = tmp_path/'weights.pt'
    weights.write_bytes(b'fixture')
    source = tmp_path/'input.mp4'
    source.write_bytes(b'fixture')
    with patch('ultralytics.YOLO') as yolo:
        yolo.return_value.names = {0:'person'}
        with pytest.raises(ValueError, match='single-class pothole'):
            run_video(weights, source, tmp_path/'out.mp4')


def test_video_uses_model_boxes_and_saves_report(tmp_path):
    weights = tmp_path/'weights.pt'
    weights.write_bytes(b'fixture')
    source = tmp_path/'input.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    for i in range(3):
        writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()
    output = tmp_path/'result.mp4'
    with patch('ultralytics.YOLO') as yolo:
        yolo.return_value.names = {0:'pothole'}
        boxes = yolo.return_value.predict.return_value[0].boxes
        boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[2, 3, 24, 25]], dtype=np.float32)
        boxes.conf.cpu.return_value = torch.tensor([.7])
        report = run_video(weights, source, output)
    assert report['frames'] == report['frames_with_candidates'] == 3
    assert Path(report['report']).is_file()
    video = cv2.VideoCapture(str(output))
    assert video.isOpened() and int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    video.release()


def test_road_support_rejects_wipers_and_keeps_road_candidates():
    from scripts.run_pothole_detector import road_supported
    mask = np.zeros((100, 100), np.uint8)
    mask[50:, :] = 255
    assert road_supported([10, 60, 40, 90], mask) == (True, 1.0)
    assert road_supported([10, 5, 40, 25], mask) == (False, 0.0)
    assert road_supported([0, 0, 100, 80], mask) == (False, .375)
    assert road_supported([-5, -5, 0, 5], mask) == (False, 0.0)


def test_merge_predictions_keeps_highest_duplicate_and_distinct_box():
    result = merge_predictions([
        ([0, 0, 20, 20], .6), ([1, 1, 21, 21], .8), ([30, 30, 40, 40], .4)
    ])
    assert result == [([1, 1, 21, 21], .8), ([30, 30, 40, 40], .4)]


def test_ensemble_runs_both_models_and_records_weights(tmp_path):
    import hashlib
    import json

    weights, second = tmp_path/'first.pt', tmp_path/'second.pt'
    weights.write_bytes(b'first')
    second.write_bytes(b'second')
    source = tmp_path/'input.avi'
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 10, (64, 48))
    assert writer.isOpened()
    writer.write(np.full((48, 64, 3), 120, np.uint8))
    writer.release()
    models = [MagicMock(), MagicMock()]
    for model, score in zip(models, [.6, .8]):
        model.names = {0: 'pothole'}
        boxes = model.predict.return_value[0].boxes
        boxes.xyxy.cpu.return_value.numpy.return_value = np.array([[2, 3, 24, 25]], dtype=np.float32)
        boxes.conf.cpu.return_value.numpy.return_value = np.array([score], dtype=np.float32)
    with patch('ultralytics.YOLO', side_effect=models):
        result = run_video(weights, source, tmp_path/'result.mp4', ensemble_weights=[second])
    report = json.loads(Path(result['report']).read_text())
    assert len(report['frames'][0]['detections']) == 1
    assert report['frames'][0]['detections'][0]['confidence'] == pytest.approx(.8)
    assert report['ensemble_weights_sha256'] == [hashlib.sha256(b'second').hexdigest()]
    assert all(model.predict.call_count == 1 for model in models)
