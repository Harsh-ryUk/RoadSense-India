"""Replay Indian-road and patch data while fine-tuning the original pothole model."""
from pathlib import Path
import json,random,hashlib,cv2,torch
from ultralytics import YOLO
root=Path('runs/india-recovery');rng=random.Random(42)
ind=Path('runs/rdd2022-india/dataset');hrp=Path('runs/hrp4k-trial/dataset');attain=Path('runs/attain-human/dataset')
trainpool=sorted((ind/'images/train').glob('*.jpg'));pos=[p for p in trainpool if (ind/'labels/train'/f'{p.stem}.txt').read_text().strip()];neg=[p for p in trainpool if not (ind/'labels/train'/f'{p.stem}.txt').read_text().strip()];rng.shuffle(pos);rng.shuffle(neg)
m=json.loads(Path('runs/attain-human/manifest.json').read_text())['records'];patch=[attain/'images/train'/Path(x['image']).name for x in m if x['split']=='train' and x['boxes']['patch'] and not x['boxes']['pothole']];rng.shuffle(patch)
train=pos[:180]+neg[:120]+sorted((hrp/'images/train').glob('*.jpg'))+patch[:60]
valpool=sorted((ind/'images/val').glob('*.jpg'));vp=[p for p in valpool if (ind/'labels/val'/f'{p.stem}.txt').read_text().strip()];vn=[p for p in valpool if not (ind/'labels/val'/f'{p.stem}.txt').read_text().strip()];vrng=random.Random(42);vrng.shuffle(vp);vrng.shuffle(vn)
patchval=[attain/'images/val'/Path(x['image']).name for x in m if x['split']=='val' and x['boxes']['patch'] and not x['boxes']['pothole']]
val=vp[:50]+vn[:50]+sorted((hrp/'images/val').glob('*.jpg'))+patchval
assert len(pos)>=180 and len(neg)>=120 and len(patch)>=60 and len(train)==510
assert set(train).isdisjoint(val)
for split,files in [('train',train),('val',val)]:
 for p in files:assert p.exists(),p
 (root/f'{split}.txt').write_text(''.join(str(p.resolve())+'\n' for p in files))
(root/'dataset.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n')
(root/'selection.json').write_text(json.dumps({'train':{'india_positive':180,'india_negative':120,'hrp':150,'patch_only':60},'validation':{'india':100,'hrp':60,'patch_only':len(patchval)},'train_paths':[str(p) for p in train],'val_paths':[str(p) for p in val],'seed':42},indent=2))
print('train',len(train),'validation',len(val),'patch validation',len(patchval),flush=True)
cv2.setNumThreads(1);torch.set_num_threads(2)
YOLO('runs/attain-human/training/weights/best.pt').train(data=str(root/'dataset.yaml'),epochs=4,imgsz=960,batch=4,device='cpu',workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=.00008,lrf=.1,warmup_epochs=0,warmup_bias_lr=.00008,mosaic=0.0,freeze=10)
