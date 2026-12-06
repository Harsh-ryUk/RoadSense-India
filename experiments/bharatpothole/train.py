"""Train an India-focused candidate without using the held-out recording date."""
from pathlib import Path
import json,random,cv2,torch
from ultralytics import YOLO
root=Path('runs/bharatpothole');bharat=root/'dataset';india=Path('runs/india-expansion/dataset');hrp=Path('runs/hrp4k-trial/dataset');attain=Path('runs/attain-human/dataset');rng=random.Random(606)
rdd=sorted((india/'images/train').glob('*.jpg'));pos=[p for p in rdd if (india/'labels/train'/f'{p.stem}.txt').read_text().strip()];neg=[p for p in rdd if not (india/'labels/train'/f'{p.stem}.txt').read_text().strip()];rng.shuffle(pos);rng.shuffle(neg)
m=json.loads(Path('runs/attain-human/manifest.json').read_text())['records'];patch=[attain/'images/train'/Path(x['image']).name for x in m if x['split']=='train' and x['boxes']['patch'] and not x['boxes']['pothole']];rng.shuffle(patch)
hrpfiles=sorted((hrp/'images/train').glob('*.jpg'));rng.shuffle(hrpfiles)
train=sorted((bharat/'images/train').glob('*.jpg'))+pos[:300]+neg[:300]+patch[:60]+hrpfiles[:100]
prior=Path('runs/rdd2022-india/dataset');ipool=sorted((prior/'images/val').glob('*.jpg'));vp=[p for p in ipool if (prior/'labels/val'/f'{p.stem}.txt').read_text().strip()];vn=[p for p in ipool if not (prior/'labels/val'/f'{p.stem}.txt').read_text().strip()];vrng=random.Random(42);vrng.shuffle(vp);vrng.shuffle(vn)
patchval=[attain/'images/val'/Path(x['image']).name for x in m if x['split']=='val' and x['boxes']['patch'] and not x['boxes']['pothole']]
val=sorted((bharat/'images/val').glob('*.jpg'))+vp[:50]+vn[:50]+patchval+sorted((hrp/'images/val').glob('*.jpg'))
assert len(train)==1460 and set(train).isdisjoint(val)
for split,paths in [('train',train),('val',val)]:
 assert all(p.is_file() for p in paths);(root/f'{split}.txt').write_text(''.join(str(p.resolve())+'\n' for p in paths))
(root/'dataset.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n');(root/'training-selection.json').write_text(json.dumps({'seed':606,'train_counts':{'bharat':700,'india_rdd_positive':300,'india_rdd_negative':300,'patch':60,'hrp':100},'validation_counts':{'bharat':375,'india_rdd':100,'patch':len(patchval),'hrp':60},'train':[str(p) for p in train],'val':[str(p) for p in val]},indent=2))
print('train',len(train),'validation',len(val),flush=True);torch.set_num_threads(2);cv2.setNumThreads(1)
YOLO('runs/india-recovery/training/weights/best.pt').train(data=str(root/'dataset.yaml'),epochs=4,imgsz=640,batch=8,device='cpu',workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=.00005,lrf=.1,warmup_epochs=0,warmup_bias_lr=.00005,mosaic=0,freeze=10)
