"""Compare prior and new checkpoints on held-out HRP4K and SVRDD patch images."""
from pathlib import Path
import cv2,torch,json,hashlib,numpy as np
from ultralytics import YOLO
root=Path('runs/hrp4k-trial');weights=[Path('runs/attain-human/training/weights/best.pt'),root/'training/weights/best.pt'];cv2.setNumThreads(1);torch.set_num_threads(2);models=[YOLO(str(p)) for p in weights]
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));aa=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,aa(a)+aa(b)-inter)
def predict(im):
 out=[]
 for model in models:
  p=model.predict(im,imgsz=960,conf=.25,iou=.7,device='cpu',verbose=False)[0];out.append([{'bbox':[float(q) for q in b],'confidence':float(s)} for b,s in zip(p.boxes.xyxy.cpu().numpy(),p.boxes.conf.cpu().numpy())])
 return out
def stats(gt,pred):
 used=set();tp=0
 for p in pred:
  v,i=max(((iou(p['bbox'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i);tp+=1
 return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp}
def totals(rows):
 out=[]
 for i in range(2):
  d={k:sum(r['scores'][i][k] for r in rows) for k in ['tp','fp','fn']};d['precision']=d['tp']/max(1,d['tp']+d['fp']);d['recall']=d['tp']/max(1,d['tp']+d['fn']);out.append(d)
 return out
def render(im,gt,pred,p,label):
 tiles=[]
 for i in range(2):
  f=im.copy();h,w=f.shape[:2];th=max(2,round(w/450))
  for b in gt:cv2.rectangle(f,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0) if label=='pothole' else (255,0,255),th)
  for b in pred[i]:
   x=b['bbox'];cv2.rectangle(f,tuple(map(int,x[:2])),tuple(map(int,x[2:])),(0,165,255),th)
  f=cv2.resize(f,(960,540));cv2.rectangle(f,(0,0),(960,32),(0,0,0),-1);cv2.putText(f,('Before' if i==0 else 'After')+f' | {label} label | orange model prediction',(8,23),0,.6,(255,255,255),2);tiles.append(f)
 cv2.imwrite(str(p),np.hstack(tiles))
rows=[];cnt={'improved':0,'regressed':0};example_written=False
for p in sorted((root/'dataset/images/test').glob('*.jpg')):
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for line in (root/'dataset/labels/test'/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 pred=predict(im);scores=[stats(gt,q) for q in pred];rows.append({'image':p.name,'gt_boxes':gt,'predictions':pred,'scores':scores})
 if gt and not example_written:
  render(im,gt,pred,root/'test-first-positive.jpg','pothole');example_written=True
 relation='improved' if scores[1]['tp']>scores[0]['tp'] else 'regressed' if scores[1]['tp']<scores[0]['tp'] else None
 if relation and cnt[relation]<6:render(im,gt,pred,root/f'test-{relation}-{cnt[relation]}.jpg','pothole');cnt[relation]+=1
print('pothole test',len(rows),totals(rows),flush=True);data={'settings':{'confidence':.25,'imgsz':960,'nms_iou':.7,'box_match_iou':.5,'patch_overlap_iou':.3,'weights_sha256':[hashlib.sha256(x.read_bytes()).hexdigest() for x in weights]},'hrp4k_test':{'summary':totals(rows),'images':rows}}
records=json.loads((root/'patch-manifest.json').read_text())['records'];patchrows=[];examples=0
for r in records:
 im=cv2.imread(str(root/'patches'/r['file_name']));assert im is not None,r['file_name'];pred=predict(im);boxes=[]
 for box,category in zip(r['objects']['bbox'],r['objects']['categories']):
  if category in (5,6):
   x,y,w,h=box;boxes.append([x,y,x+w,y+h])
 score=[]
 for ps in pred:
  score.append({'boxes':len(ps),'patch_overlap_predictions':sum(max((iou(p['bbox'],b) for b in boxes),default=0)>=.3 for p in ps),'images_with_predictions':int(bool(ps))})
 patchrows.append({'image':r['file_name'],'region':r['region'],'patches':boxes,'predictions':pred,'scores':score})
 if len(patchrows)==1:render(im,boxes,pred,root/'patch-first.jpg','patch')
 if score[0]['patch_overlap_predictions']>score[1]['patch_overlap_predictions'] and examples<6:render(im,boxes,pred,root/f'patch-improved-{examples}.jpg','patch');examples+=1
summary=[]
for i in range(2):summary.append({k:sum(r['scores'][i][k] for r in patchrows) for k in ('boxes','patch_overlap_predictions','images_with_predictions')})
data['svrdd_patch_test']={'summary':summary,'images':patchrows};(root/'evaluation.json').write_text(json.dumps(data,indent=2));print('patch test',len(patchrows),summary,flush=True)
