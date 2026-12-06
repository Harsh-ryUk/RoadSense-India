"""Compare fixed confidence sweeps on validation partitions, never the test set."""
from pathlib import Path
import json,random,cv2,torch
from ultralytics import YOLO
root=Path('runs/india-recovery');torch.set_num_threads(2);cv2.setNumThreads(1)
models=[YOLO('runs/attain-human/training/weights/best.pt'),YOLO('runs/hrp4k-trial/training/weights/best.pt')]
base=Path('runs/rdd2022-india/dataset'); pool=sorted((base/'images/val').glob('*.jpg'));positive=[x for x in pool if (base/'labels/val'/f'{x.stem}.txt').read_text().strip()];negative=[x for x in pool if not (base/'labels/val'/f'{x.stem}.txt').read_text().strip()];rng=random.Random(42);rng.shuffle(positive);rng.shuffle(negative)
sets={'india':positive[:50]+negative[:50],'hrp':[x for x in sorted(Path('runs/hrp4k-trial/dataset/images/val').glob('*.jpg'))]}
def overlap(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda b:max(0,b[2]-b[0])*max(0,b[3]-b[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def score(gt,preds,t):
 used=set();tp=0;pred=[x for x in preds if x['conf']>=t]
 for b in pred:
  v,i=max(((overlap(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:tp+=1;used.add(i)
 return (tp,len(pred)-tp,len(gt)-tp)
report={'confidence_candidates':[.03,.05,.1,.15,.2,.25,.3], 'source':'validation only','imgsz':960,'sets':{}}
for name,files in sets.items():
 rows=[]
 for p in files:
  im=cv2.imread(str(p));h,w=im.shape[:2];gt=[];lab=p.parent.parent.parent/'labels'/p.parent.name/(p.stem+'.txt')
  for line in lab.read_text().splitlines():
   _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
  pred=[]
  for m in models:
   res=m.predict(im,imgsz=960,conf=.03,iou=.7,device='cpu',verbose=False)[0];pred.append([{'box':[float(x) for x in b],'conf':float(c)} for b,c in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy())])
  rows.append({'file':p.name,'gt':gt,'predictions':pred})
 summary={}
 for t in report['confidence_candidates']:
  totals=[]
  for i in range(2):
   ss=[score(r['gt'],r['predictions'][i],t) for r in rows];tp,fp,fn=map(sum,zip(*ss));totals.append({'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn)})
  summary[str(t)]=totals
 report['sets'][name]={'summary':summary,'rows':rows};print(name,'images',len(rows),'summary',summary,flush=True)
(root/'diagnosis.json').write_text(json.dumps(report,indent=2))
