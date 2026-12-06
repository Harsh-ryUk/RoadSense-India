"""Compare frozen models on the IDS-JODHA clear-road preview, sampled at 5 Hz."""
from pathlib import Path
import hashlib
import json
import os
import sys
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions

root = Path('runs/cmird')
device = os.environ.get('CMIRD_DEVICE','cpu')
source = Path('runs/internet_dashcam_20261004/jodhpur_clear.mp4')
weights = [Path('runs/hrp4k-trial/training/weights/best.pt'),
           Path('runs/bharatpothole/training/weights/best.pt'),
           root / 'training/weights/best.pt']
torch.set_num_threads(2)
cv2.setNumThreads(1)
models = [YOLO(str(p)) for p in weights]
cap = cv2.VideoCapture(str(source))
fps = cap.get(cv2.CAP_PROP_FPS)
assert abs(fps - 25) < .01
out = cv2.VideoWriter(str(root/'jodhpur-before-after.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 5, (1920, 600))
assert out.isOpened()
calibration = json.loads((root/'calibration.json').read_text())['chosen']
calout = cv2.VideoWriter(str(root/'jodhpur-before-after-calibrated.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 5, (1920, 600))
assert calout.isOpened()
rows = []
index = 0
while True:
    ok, image = cap.read()
    if not ok:
        break
    if index % 5:
        index += 1
        continue
    image = cv2.resize(image, (960, 540))
    raw = []
    for model in models:
        result = model.predict(image, imgsz=960, conf=.1, iou=.7, device=device, verbose=False)[0]
        raw.append([(box.tolist(), float(score)) for box, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy())])
    pairs = [merge_predictions(raw[0] + raw[1]), merge_predictions(raw[0] + raw[2])]
    cal_threshold = calibration['threshold'] if calibration else .1
    cal_boxes = raw[2] if calibration and calibration['mode'] == 'candidate_only' else pairs[1]
    cal_boxes = [(b,c) for b,c in cal_boxes if c >= cal_threshold]
    tiles = []
    for title, boxes in zip(('BEFORE: prior Bharat model', 'AFTER: CMIRD candidate'), pairs):
        panel = image.copy()
        for box, score in boxes:
            p = [int(v) for v in box]
            cv2.rectangle(panel, p[:2], p[2:], (0, 165, 255), 2)
            cv2.putText(panel, f'candidate {score:.2f}', (p[0], max(20, p[1]-5)), 0, .5, (0,165,255), 1)
        tile = np.zeros((600,960,3), dtype=np.uint8)
        tile[60:] = panel
        cv2.putText(tile, title, (12,25), 0, .65, (255,255,255), 2)
        cv2.putText(tile, f'Jodhpur preview | {index/fps:.1f}s | no pothole ground truth', (12,48), 0, .52, (0,220,255), 1)
        tiles.append(tile)
    out.write(np.hstack(tiles))
    panel = image.copy()
    for box, score in cal_boxes:
        p = [int(v) for v in box]
        cv2.rectangle(panel,p[:2],p[2:],(0,165,255),2)
        cv2.putText(panel,f'candidate {score:.2f}',(p[0],max(20,p[1]-5)),0,.5,(0,165,255),1)
    caltile = np.zeros((600,960,3),dtype=np.uint8)
    caltile[60:] = panel
    cv2.putText(caltile, f'AFTER: validation-selected {cal_threshold:.2f}', (12,25), 0, .65, (255,255,255), 2)
    cv2.putText(caltile, f'Jodhpur preview | {index/fps:.1f}s | no pothole ground truth', (12,48), 0, .52, (0,220,255), 1)
    calout.write(np.hstack([tiles[0],caltile]))
    rows.append({'frame': index, 'seconds': index/fps, 'before': [{'box': b, 'confidence': c} for b,c in pairs[0]], 'after': [{'box': b, 'confidence': c} for b,c in pairs[1]], 'after_calibrated': [{'box': b, 'confidence': c} for b,c in cal_boxes]})
    if len(rows) % 10 == 0:
        print('video samples', len(rows), flush=True)
    index += 1
cap.release()
out.release()
calout.release()
assert len(rows) == 50
report = {'source': 'https://shaaashvat.github.io/ids-jodha/', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'weight_sha256': [hashlib.sha256(p.read_bytes()).hexdigest() for p in weights], 'sampling': 'every fifth frame at 5fps; original duration preserved', 'confidence': .1, 'calibration': calibration, 'size': 960, 'device': device, 'ground_truth': None, 'frames': rows}
(root/'jodhpur-before-after.json').write_text(json.dumps(report, indent=2))
print('frames with alerts:', [sum(bool(row[k]) for row in rows) for k in ('before','after','after_calibrated')], flush=True)
