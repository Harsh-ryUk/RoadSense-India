"""Fine-tune on the publisher's training partition only."""
from pathlib import Path
import json,cv2,torch
from ultralytics import YOLO
root=Path('runs/hrp4k-trial');d=json.loads((root/'manifest.json').read_text());expected={'train':150,'valid':60,'test':100}
for split,n in expected.items():
 rows=[x for x in d['records'] if x['split']==split];assert len(rows)==n,(split,len(rows));actual='val' if split=='valid' else split
 assert {p.name for p in (root/'dataset/images'/actual).glob('*.jpg')}=={r['file'] for r in rows}
cv2.setNumThreads(1);torch.set_num_threads(2)
model=YOLO('runs/attain-human/training/weights/best.pt');model.train(data=str(root/'dataset/data.yaml'),epochs=5,imgsz=960,batch=4,device='cpu',workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=.00005,lrf=.1,mosaic=0.0)
