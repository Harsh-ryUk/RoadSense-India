"""Explore 2x2 overlapping tiles only on HRP4K validation images."""
from pathlib import Path
import cv2,torch,json,math
from ultralytics import YOLO
root=Path('runs/india-recovery');torch.set_num_threads(2);cv2.setNumThreads(1);model=YOLO(str(root/'training/weights/best.pt'))
def overlap(a,b):
 i=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1]);return i/max(1e-9,area(a)+area(b)-i)
def infer(im,tiled):
 h,w=im.shape[:2];out=[];cw=math.ceil(w*.60);ch=math.ceil(h*.60)
 windows=[(0,0,w,h)] if not tiled else [(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]
 for x,y,x2,y2 in windows:
  r=model.predict(im[y:y2,x:x2],imgsz=960,conf=.03,iou=.7,device='cpu',verbose=False)[0]
  for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()):out.append({'box':[float(b[0]+x),float(b[1]+y),float(b[2]+x),float(b[3]+y)],'confidence':float(c)})
 if tiled and out:
  boxes=[[b['box'][0],b['box'][1],b['box'][2]-b['box'][0],b['box'][3]-b['box'][1]] for b in out];indices=cv2.dnn.NMSBoxes(boxes,[b['confidence'] for b in out],.03,.7);out=[out[int(i)] for i in np.asarray(indices).reshape(-1)] if len(indices) else []
 return sorted(out,key=lambda x:-x['confidence'])
def score(gt,p,t):
 used=set();p=[x for x in p if x['confidence']>=t]
 for b in p:
  v,i=max(((overlap(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i)
 return len(used),len(p)-len(used),len(gt)-len(used)
import numpy as np
idir=Path('runs/hrp4k-trial/dataset/images/val');ldir=Path('runs/hrp4k-trial/dataset/labels/val');rows=[]
for p in sorted(idir.glob('*.jpg')):
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for s in (ldir/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,s.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 rows.append({'file':p.name,'gt':gt,'predictions':[infer(im,False),infer(im,True)]})
 if len(rows)%10==0:print('frames',len(rows),flush=True)
summary={}
for t in [.1,.15,.2,.25]:
 summary[str(t)]=[]
 for model in range(2):
  ss=[score(r['gt'],r['predictions'][model],t) for r in rows];tp,fp,fn=map(sum,zip(*ss));summary[str(t)].append({'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn)})
(root/'tiling-validation.json').write_text(json.dumps({'settings':{'tiles':'2x2; each tile 60% width and height; NMS 0.7','images':len(rows),'imgsz':960},'summary':summary,'rows':rows},indent=2));print(summary,flush=True)
