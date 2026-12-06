"""Fine-tune the prior Bharat checkpoint on CMIRD plus replay data."""
from pathlib import Path
import json
import os
import cv2
import torch
from ultralytics import YOLO

root=Path('runs/cmird')
previous=json.loads(Path('runs/bharatpothole/training-selection.json').read_text())
manifest=json.loads((root/'manifest.json').read_text())['records']
numbered={r['file'] for r in manifest if r['split']=='train' and r['group'].startswith('video_')}
train=[Path(p) for p in previous['train']]+[p for p in sorted((root/'dataset/images/train').glob('*.jpg')) if p.name in numbered]
val=[Path(p) for p in previous['val']]+sorted((root/'dataset/images/val').glob('*.jpg'))
assert all(x.is_file() for x in train+val)
for split, items in [('train',train),('val',val)]:
    (root/f'{split}.txt').write_text(''.join(f'{x.resolve()}\n' for x in items))
(root/'dataset.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n')
(root/'training-selection.json').write_text(json.dumps({'train':[str(p) for p in train],'val':[str(p) for p in val]},indent=2))
print('train',len(train),'validation',len(val),flush=True)
torch.set_num_threads(2)
cv2.setNumThreads(1)
device=os.environ.get('CMIRD_DEVICE','cpu')
YOLO('runs/bharatpothole/training/weights/best.pt').train(data=str(root/'dataset.yaml'),epochs=4,imgsz=640,batch=8,device=device,workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=.00005,lrf=.1,warmup_epochs=0,warmup_bias_lr=.00005,mosaic=0,freeze=10)
