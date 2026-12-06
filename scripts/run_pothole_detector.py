"""Run a separately trained pothole detector on a video.

Example:
    python scripts/run_pothole_detector.py --weights runs/pothole-evaluation/training/weights/best.pt --source input.mp4 --output runs/pothole-output.mp4
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def road_supported(box, road_mask, minimum=.4):
    """Return support fraction in a clipped box, or zero when its area is empty."""
    import numpy as np

    h, w = road_mask.shape
    x0, y0, x1, y1 = box
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return False, 0.0
    fraction = float(np.mean(road_mask[y0:y1, x0:x1] > 0))
    return fraction >= minimum, fraction


def merge_predictions(predictions, iou_threshold=.7):
    """Merge scored xyxy boxes from pothole models using class-agnostic NMS."""
    def iou(a, b):
        intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1]))
        area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])
        return intersection / max(1e-9, area(a) + area(b) - intersection)

    kept = []
    for box, confidence in sorted(predictions, key=lambda item: -item[1]):
        if all(iou(box, prior_box) <= iou_threshold for prior_box, _ in kept):
            kept.append((box, confidence))
    return kept


def run_video(weights, source, output, device='cpu', confidence=.25, image_size=416,
              road_config=None, road_overlap=.4, ensemble_weights=None):
    import cv2
    from ultralytics import YOLO

    weights, source, output = Path(weights), Path(source), Path(output)
    extra_weights = [Path(p) for p in (ensemble_weights or [])]
    if not weights.is_file():
        raise FileNotFoundError(f'Pothole checkpoint does not exist: {weights}')
    if not source.is_file():
        raise FileNotFoundError(f'Video does not exist: {source}')
    for extra in extra_weights:
        if not extra.is_file():
            raise FileNotFoundError(f'Pothole checkpoint does not exist: {extra}')
    if any(p.resolve() in (output.resolve(), source.resolve()) for p in [weights, *extra_weights]) or source.resolve() == output.resolve():
        raise ValueError('Source, output and weights must be different files')
    if not 0 <= confidence <= 1 or image_size <= 0:
        raise ValueError('Confidence must be between 0 and 1; image size must be positive')
    if not 0 <= road_overlap <= 1:
        raise ValueError('Road overlap must be between 0 and 1')
    road_detector = None
    if road_config is not None:
        import yaml
        from src.utils.runtime import validate_config
        from src.utils.checkpoint import resolve_local_checkpoint_config
        from src.lane_detection.segformer_lane_detector import SegFormerLaneDetector

        config_path = Path(road_config)
        config = resolve_local_checkpoint_config(validate_config(yaml.safe_load(config_path.read_text())), config_path)
        keys = ('model_name', 'input_size', 'road_class_ids', 'frame_roi', 'roi_top_fraction',
                'min_road_coverage', 'local_files_only', 'keep_bottom_components', 'jodhpur_windshield')
        road_detector = SegFormerLaneDetector(device=device, **{
            key: value for key, value in config.get('segmentation', {}).items() if key in keys})
    models = [YOLO(str(p)) for p in [weights, *extra_weights]]
    if any(set(model.names.values()) != {'pothole'} for model in models):
        raise ValueError('Expected a single-class pothole checkpoint')
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f'Cannot open video: {source}')
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ValueError('Input video has invalid dimensions or frame rate')
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise OSError(f'Cannot create video: {output}')
    rows = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            predictions = []
            for model in models:
                result = model.predict(frame, imgsz=image_size, conf=confidence, iou=.7,
                                       device=device, verbose=False)[0]
                predictions.extend((box, float(score)) for box, score in zip(
                    result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()))
            if len(models) > 1:
                predictions = merge_predictions(predictions)
            road = road_detector.detect(frame) if road_detector else None
            detections = []
            rejected = []
            for box, score in predictions:
                coords = [int(x) for x in box]
                fraction = None
                if road is not None:
                    supported, fraction = road_supported(coords, road['lane_mask'], road_overlap)
                    if not road['road_observed'] or not supported:
                        rejected.append({'bbox_xyxy': coords, 'confidence': float(score),
                                         'road_fraction': fraction,
                                         'reason': 'road_unknown' if not road['road_observed'] else 'insufficient_road'})
                        continue
                cv2.rectangle(frame, tuple(coords[:2]), tuple(coords[2:]), (0, 165, 255), 2)
                cv2.putText(frame, f'Pothole candidate {score:.2f}', (coords[0], max(18, coords[1] - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 165, 255), 2)
                detections.append({'bbox_xyxy': coords, 'confidence': float(score), 'road_fraction': fraction})
            if road is not None:
                status = road['road_status']
                color = (0, 200, 255) if status != 'observed' else (255, 255, 255)
                cv2.putText(frame, f'Road: {status} | Suppressed: {len(rejected)}',
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            writer.write(frame)
            rows.append({'frame': len(rows) + 1, 'detections': detections, 'rejected': rejected,
                         'road_status': road['road_status'] if road is not None else None})
    finally:
        capture.release()
        writer.release()
    if not rows:
        raise ValueError(f'Video has no decodable frames: {source}')
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    report = {'source_sha256': digest(source), 'weights_sha256': digest(weights),
              'ensemble_weights_sha256': [digest(p) for p in extra_weights],
              'ensemble_nms_iou': .7 if extra_weights else None,
              'fps': fps, 'size': [width, height], 'confidence_threshold': confidence,
               'image_size': image_size, 'device': device, 'road_config': str(road_config) if road_config else None,
              'road_config_sha256': digest(Path(road_config)) if road_config else None,
              'road_overlap_threshold': road_overlap if road_config else None, 'frames': rows}
    report_path = output.with_suffix('.json')
    report_path.write_text(json.dumps(report, indent=2))
    return {'video': str(output), 'report': str(report_path), 'frames': len(rows),
            'frames_with_candidates': sum(bool(row['detections']) for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--image-size', type=int, default=416)
    parser.add_argument('--ensemble-weights', action='append', default=[],
                        help='Additional single-class pothole checkpoint; may be repeated')
    parser.add_argument('--road-config', type=Path, help='Only show candidates supported by this road mask')
    parser.add_argument('--road-overlap', type=float, default=.4)
    args = parser.parse_args()
    try:
        print(json.dumps(run_video(args.weights, args.source, args.output, args.device,
                                   args.confidence, args.image_size, args.road_config, args.road_overlap,
                                   args.ensemble_weights), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Pothole video failed: {exc}\n')


if __name__ == '__main__':
    main()
