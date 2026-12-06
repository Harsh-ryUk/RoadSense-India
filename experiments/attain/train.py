"""Fine-tune the previous model with expert-labeled potholes and patch negatives."""
from pathlib import Path
import json,random,cv2,torch
from ultralytics import YOLO
root=Path('runs/attain-human'); rng=random.Random(42);manifest=json.loads((root/'manifest.json').read_text())['records']
train=[r for r in manifest if r['split']=='train'];pos=[r for r in train if r['boxes']['pothole']];patch=[r for r in train if r['boxes']['patch'] and not r['boxes']['pothole']];other=[r for r in train if not r['boxes']['patch'] and not r['boxes']['pothole']];rng.shuffle(other)
selected=pos+patch+other[:100]
attain=[root/'dataset/images/train'/Path(r['image']).name for r in selected]
ind=sorted(Path('runs/rdd2022-india/dataset/images/train').glob('*.jpg'));kent=sorted(Path('runs/kent-potholes/dataset/images/train').glob('*.jpg'));rng.shuffle(ind);rng.shuffle(kent)
train_files=attain+ind[:800]+kent[:350]
val_files=sorted((root/'dataset/images/val').glob('*.jpg'))+sorted(Path('runs/rdd2022-india/dataset/images/val').glob('*.jpg'))+sorted(Path('runs/kent-potholes/dataset/images/val').glob('*.jpg'))
for split,imgs in [('train',train_files),('val',val_files)]:
 (root/f'{split}.txt').write_text(''.join(str(p.resolve())+'\n' for p in imgs));print(split,len(imgs),flush=True)
(root/'data.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n')
(root/'train-selection.json').write_text(json.dumps({'seed':42,'attain_positive':len(pos),'attain_patch_only':len(patch),'attain_other':min(100,len(other)),'india':min(800,len(ind)),'kent':min(350,len(kent)),'attain_paths':[str(p) for p in attain]},indent=2))
cv2.setNumThreads(1);torch.set_num_threads(2)
YOLO('runs/rdd2022-india/mixed/training/weights/best.pt').train(data=str(root/'data.yaml'),epochs=4,imgsz=416,batch=8,device='cpu',workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=.0001,lrf=.1)
