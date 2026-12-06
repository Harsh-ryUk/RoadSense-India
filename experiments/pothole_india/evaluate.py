import cv2, torch, json, numpy as np, hashlib
from pathlib import Path
from ultralytics import YOLO
root=Path('runs/rdd2022-india');torch.set_num_threads(2);cv2.setNumThreads(1)
weights=[Path('runs/kent-potholes/training/weights/best.pt'),Path('runs/detect/runs/rdd2022-india/training/weights/best.pt')]; models=[YOLO(str(p)) for p in weights]
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def score(gt,pred,th=.5):
 used=set();tp=0
 for b in pred:
  v,i=max(((iou(b,g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=th:tp+=1;used.add(i)
 return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp}
def infer(im):
 result=[]
 for m in models:
  p=m.predict(im,imgsz=416,conf=.25,iou=.7,device='cpu',verbose=False)[0]
  result.append([{'box':[float(x) for x in b],'confidence':float(s)} for b,s in zip(p.boxes.xyxy.cpu().numpy(),p.boxes.conf.cpu().numpy())])
 return result
def totals(rows):
 out=[]
 for n in range(2):
  s={k:sum(r['scores'][n][k] for r in rows) for k in ('tp','fp','fn')};s['precision']=s['tp']/max(1,s['tp']+s['fp']);s['recall']=s['tp']/max(1,s['tp']+s['fn']);out.append(s)
 return out
rows=[]
for p in sorted((root/'dataset/images/test').glob('*.jpg')):
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for line in (root/'dataset/labels/test'/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 pred=infer(im); scores=[score(gt,[b['box'] for b in pp]) for pp in pred]; rows.append({'image':p.name,'gt':gt,'scores':scores})
 if scores[1]['tp']>scores[0]['tp']:
  tiles=[]
  for n in range(2):
   pic=im.copy()
   for b in gt:cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),3)
   for pred_box in pred[n]:
    b=pred_box['box'];cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),3)
   cv2.putText(pic,('Before' if n==0 else 'After')+' | green label / orange prediction',(8,25),0,.55,(255,255,255),2);tiles.append(pic)
  cv2.imwrite(str(root/f'rdd-comparison-{p.stem}.jpg'),np.hstack(tiles))
print('RDD',totals(rows),flush=True)
report={'settings':{'confidence':.25,'nms_iou':.7,'match_iou':.5,'imgsz':416,'weights_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in weights]},'rdd_test':{'summary':totals(rows),'frames':rows}}
d=json.loads((root/'genova_annotations.json').read_text()); selected=json.loads((root/'genova-selected.json').read_text()); rows=[]
for ix,item in enumerate(selected):
 p=root/'genova'/item['file_name'];im=cv2.imread(str(p)); gt=[]
 for a in d['annotations']:
  if a['image_id']==item['id'] and a['category_id']==3:
   x,y,w,h=a['bbox'];gt.append([x,y,x+w,y+h])
 pred=infer(im); r={'image':item['file_name'],'video':item['video'],'seconds':item['t'],'gt':gt,'predictions':pred,'scores':[score(gt,[b['box'] for b in pp]) for pp in pred]}; rows.append(r)
 if any(s['tp'] for s in r['scores']):
  tiles=[]
  for n in range(2):
   pic=im.copy()
   for b in gt: cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),5)
   for b in pred[n]:
    b=b['box']; cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),4)
   pic=cv2.resize(pic,(960,540));cv2.putText(pic,('Before' if n==0 else 'After')+' | green: dataset label | orange: prediction',(10,30),0,.65,(255,255,255),2);tiles.append(pic)
  cv2.imwrite(str(root/f'genova-comparison-{ix:02d}.jpg'),np.hstack(tiles))
report['genova']={'summary':totals(rows),'frames':rows,'note':'Only frames with a pothole annotation; labels are AI-generated/reviewed, not independent human ground truth.'}
(root/'comparison.json').write_text(json.dumps(report,indent=2));print('Genova',totals(rows),flush=True)
rows=[]; kent=Path('runs/kent-potholes/dataset')
for p in sorted((kent/'images/test').glob('*.jpg')):
 if p.name in ('Pothole-268.jpg','Pothole-271.jpg'):continue
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for line in (kent/'labels/test'/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 pred=infer(im);rows.append({'image':p.name,'scores':[score(gt,[b['box'] for b in pp]) for pp in pred]})
report['kent_test']={'summary':totals(rows),'images':len(rows),'note':'Two invalid labels skipped; this test set was not used for the current training.'};(root/'comparison.json').write_text(json.dumps(report,indent=2));print('Kent',totals(rows),flush=True)
