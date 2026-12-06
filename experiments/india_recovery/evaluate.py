"""Evaluate original, problematic, and recovery checkpoints on fixed samples."""
from pathlib import Path
import json,hashlib,cv2,torch,numpy as np
from ultralytics import YOLO
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions
root=Path('runs/india-recovery');cv2.setNumThreads(1);torch.set_num_threads(2)
weights=[Path('runs/attain-human/training/weights/best.pt'),Path('runs/hrp4k-trial/training/weights/best.pt'),root/'training/weights/best.pt'];models=[YOLO(str(p)) for p in weights];selected=json.loads((root/'validation.json').read_text())['selected_threshold'];thresholds=sorted(set([.25,selected]))
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def predict(im):
 out=[]
 for m in models:
  p=m.predict(im,imgsz=960,conf=.03,iou=.7,device='cpu',verbose=False)[0];out.append([{'box':[float(x) for x in b],'confidence':float(c)} for b,c in zip(p.boxes.xyxy.cpu().numpy(),p.boxes.conf.cpu().numpy())])
 merged=merge_predictions([(p['box'],p['confidence']) for j in (1,2) for p in out[j]])
 out.append([{'box':list(box),'confidence':conf} for box,conf in merged])
 return out
def score(gt,pred,t):
 used=set();filtered=[p for p in pred if p['confidence']>=t]
 for b in filtered:
  v,i=max(((iou(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i)
 return {'tp':len(used),'fp':len(filtered)-len(used),'fn':len(gt)-len(used),'matched':sorted(used)}
def totals(rows,t):
 out=[]
 for model in range(4):
  s=[score(r['gt'],r['predictions'][model],t) for r in rows];d={k:sum(x[k] for x in s) for k in ('tp','fp','fn')};d['precision']=d['tp']/max(1,d['tp']+d['fp']);d['recall']=d['tp']/max(1,d['tp']+d['fn']);out.append(d)
 return out
def render(im,r,path,target_index,t):
 gt=r['gt'];b=gt[target_index];h,w=im.shape[:2];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2;cw=min(w,max(450,int((b[2]-b[0])*5)));ch=min(h,max(300,int((b[3]-b[1])*7)));x0=max(0,min(w-cw,int(cx-cw/2)));y0=max(0,min(h-ch,int(cy-ch/2)));out=[]
 for idx in (1,3):
  f=im.copy();th=max(2,round(w/600))
  for q in gt:cv2.rectangle(f,tuple(map(int,q[:2])),tuple(map(int,q[2:])),(0,255,0),th)
  for pred in r['predictions'][idx]:
   if pred['confidence']>=t:
    q=pred['box'];cv2.rectangle(f,tuple(map(int,q[:2])),tuple(map(int,q[2:])),(0,165,255),th)
  tile=cv2.resize(f[y0:y0+ch,x0:x0+cw],(900,600));cv2.rectangle(tile,(0,0),(900,35),(0,0,0),-1);cv2.putText(tile,('Before' if idx==1 else 'After')+f' | green human label | orange prediction | conf {t:.2f}',(6,24),0,.55,(255,255,255),2);out.append(tile)
 cv2.imwrite(str(path),np.hstack(out))
report={'settings':{'weights_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in weights],'model_order':['original','china_only_retrain','india_recovery','ensemble_china_and_india'],'confidence_thresholds':thresholds,'selected_threshold_from_validation':selected,'image_size':960,'nms_iou':.7,'match_iou':.5,'patch_overlap_iou':.3},'sets':{}}
sets={'hrp_same_heldout':(Path('runs/hrp4k-trial/dataset/images/test'),Path('runs/hrp4k-trial/dataset/labels/test')),'india_extra':(root/'india_extra/images',root/'india_extra/labels')}
for name,(idir,ldir) in sets.items():
 rows=[]
 for p in sorted(idir.glob('*.jpg')):
  im=cv2.imread(str(p));assert im is not None,p;h,w=im.shape[:2];gt=[]
  for line in (ldir/f'{p.stem}.txt').read_text().splitlines():
   _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
  rows.append({'image':p.name,'gt':gt,'predictions':predict(im)})
 summary={str(t):totals(rows,t) for t in thresholds};report['sets'][name]={'summary':summary,'rows':rows};print(name,len(rows),summary,flush=True)
 for t in thresholds:
  wins=[]
  for r in rows:
   before=score(r['gt'],r['predictions'][1],t);after=score(r['gt'],r['predictions'][3],t);recovered=set(after['matched'])-set(before['matched'])
   if recovered:wins.append((r,min(recovered)))
  if wins:
   r,i=wins[0];render(cv2.imread(str(idir/r['image'])),r,root/f'{name}-recovered-{str(t).replace(".","_")}.jpg',i,t)
  else:
   r=next((r for r in rows if r['gt']),None)
   if r:render(cv2.imread(str(idir/r['image'])),r,root/f'{name}-example-{str(t).replace(".","_")}.jpg',0,t)
patch=json.loads(Path('runs/hrp4k-trial/patch-manifest.json').read_text())['records'];patchrows=[]
for r in patch:
 im=cv2.imread(str(Path('runs/hrp4k-trial/patches')/r['file_name']));assert im is not None,r['file_name'];gt=[]
 for b,c in zip(r['objects']['bbox'],r['objects']['categories']):
  if c in (5,6):
   x,y,w,h=b;gt.append([x,y,x+w,y+h])
 patchrows.append({'image':r['file_name'],'patches':gt,'predictions':predict(im)})
summary={}
for t in thresholds:
 totals=[]
 for i in range(4):
  boxes=[b for row in patchrows for b in row['predictions'][i] if b['confidence']>=t];overlaps=sum(max((iou(b['box'],q) for q in row['patches']),default=0)>=.3 for row in patchrows for b in row['predictions'][i] if b['confidence']>=t);alerts=sum(any(b['confidence']>=t for b in row['predictions'][i]) for row in patchrows);totals.append({'predictions':len(boxes),'patch_overlap_predictions':overlaps,'images_with_alert':alerts})
 summary[str(t)]=totals
report['sets']['patch_heldout']={'summary':summary,'rows':patchrows};print('patch',len(patchrows),summary,flush=True);(root/'evaluation.json').write_text(json.dumps(report,indent=2))
