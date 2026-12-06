"""Train a CMIRD-focused pothole candidate on a GPU or CPU.

Only previously selected numbered-video training frames are used; held-out
CMIRD video_05 and video_23 remain outside the training set.
"""
from pathlib import Path
import json
import os
import random
import cv2
import torch
from ultralytics import YOLO

root = Path('runs/cmird-gpu')
prior = Path('runs/cmird')
manifest = json.loads((prior / 'manifest.json').read_text())['records']
train = [r for r in manifest if r['split'] == 'train' and r['group'].startswith('video_')]
val = [r for r in manifest if r['split'] == 'val']
assert {r['group'] for r in train}.isdisjoint({'video_05', 'video_23'})
assert len([r for r in train if r['boxes']]) == 148
assert len([r for r in train if not r['boxes']]) == 369
selected = []
for r in train:
    copies = 4 if r['boxes'] else 1
    for i in range(copies):
        name = f'{r["file"][:-4]}_{i}.jpg'
        image = root / 'dataset' / 'images' / 'train' / name
        label = root / 'dataset' / 'labels' / 'train' / f'{name[:-4]}.txt'
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        src_image = prior / 'dataset' / 'images' / 'train' / r['file']
        src_label = prior / 'dataset' / 'labels' / 'train' / f'{r["file"][:-4]}.txt'
        if not image.exists(): os.link(src_image, image)
        if not label.exists(): os.link(src_label, label)
        selected.append(image)
previous = json.loads(Path('runs/bharatpothole/training-selection.json').read_text())
replay = [Path(p) for p in previous['train']]
random.Random(2026).shuffle(replay)
replay = replay[:700]
selected.extend(replay)
validation = [prior / 'dataset' / 'images' / 'val' / r['file'] for r in val]
assert all(p.is_file() for p in selected + validation)
for split, paths in [('train', selected), ('val', validation)]:
    (root / f'{split}.txt').write_text(''.join(f'{p.resolve()}\n' for p in paths))
(root / 'dataset.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n')
(root / 'selection.json').write_text(json.dumps({'cmird_positive_unique':148,'cmird_positive_copies':4,'cmird_negative':369,'replay':len(replay),'validation_group':'video_05','validation_frames':len(validation),'train':[str(p) for p in selected], 'validation':[str(p) for p in validation]}, indent=2))
print('train', len(selected), 'validation', len(validation), 'device', os.environ.get('CMIRD_DEVICE','mps'), flush=True)
torch.set_num_threads(2)
cv2.setNumThreads(1)
YOLO(str(prior/'training/weights/best.pt')).train(
    data=str(root/'dataset.yaml'), epochs=15, patience=6, imgsz=960,
    batch=4, device=os.environ.get('CMIRD_DEVICE','mps'), workers=0,
    seed=42, deterministic=True, project=str(root.resolve()), name='training',
    exist_ok=False, plots=False, verbose=False, optimizer='AdamW', lr0=.0002,
    lrf=.1, warmup_epochs=1, mosaic=.25, close_mosaic=3, scale=.3,
    fliplr=.5, freeze=0, amp=False)
