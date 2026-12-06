"""Compare fixed weights on expert-labeled data and an independent video-frame source."""
import json,hashlib,cv2,torch,numpy as np
from pathlib import Path
from ultralytics import YOLO
root=Path('runs/attain-human');torch.set_num_threads(2);cv2.setNumThreads(1)
weights=[Path('runs/rdd2022-india/mixed/training/weights/best.pt'),root/'training/weights/best.pt'];models=[YOLO(str(p)) for p in weights]
def iou(a,b):
 x=max(0,min(a[2],b[2])-max(a[0],b[0]));y=max(0,min(a[3],b[3])-max(a[1],b[1]));inter=x*y;area=lambda b:max(0,b[2]-b[0])*max(0,b[3]-b[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def evaluate(im,gt,confusers):
 res=[]
 for model in models:
  p=model.predict(im,imgsz=640,conf=.25,iou=.7,device='cpu',verbose=False)[0];boxes=[{'box':[float(x) for x in b],'confidence':float(s)} for b,s in zip(p.boxes.xyxy.cpu().numpy(),p.boxes.conf.cpu().numpy())];used=set();tp=0;confusion=0
  for b in boxes:
   box=b['box']; v,i=max(((iou(box,g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
   if v>=.5:tp+=1;used.add(i)
   elif max((iou(box,g) for g in confusers),default=0)>=.3 and max((iou(box,g) for g in gt),default=0)<.3:confusion+=1
  res.append({'tp':tp,'fp':len(boxes)-tp,'fn':len(gt)-tp,'lookalike_matches':confusion,'boxes':boxes})
 return res
def report(rows):
 output=[]
 for i in range(2):
  s={k:sum(r['results'][i][k] for r in rows) for k in ('tp','fp','fn','lookalike_matches')};s['precision']=s['tp']/max(1,s['tp']+s['fp']);s['recall']=s['tp']/max(1,s['tp']+s['fn']);output.append(s)
 return output
def picture(im,gt,look,results,path):
 tiles=[]
 for i in range(2):
  pic=im.copy()
  for group,color in [(gt,(0,255,0)),(look,(255,0,255))]:
   for b in group:cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),color,2)
  for p in results[i]['boxes']:
   b=p['box'];cv2.rectangle(pic,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),2)
  pic=cv2.resize(pic,(720,480));cv2.rectangle(pic,(0,0),(720,30),(0,0,0),-1);cv2.putText(pic,('Before' if i==0 else 'After')+' | green: pothole label | purple: patch/manhole',(5,22),0,.5,(255,255,255),1);tiles.append(pic)
 cv2.imwrite(str(path),np.hstack(tiles))
manifest=json.loads((root/'manifest.json').read_text())['records'];rows=[];examples=0
for r in manifest:
 if r['split']!='val':continue
 im=cv2.imread(r['image']);gt=r['boxes']['pothole'];patch=r['boxes']['patch'];res=evaluate(im,gt,patch);rows.append({'image':Path(r['image']).name,'gt_count':len(gt),'patch_count':len(patch),'results':res})
 if res[1]['tp']>res[0]['tp'] and examples<5:
  picture(im,gt,patch,res,root/f'attain-640-before-after-{examples}.jpg');examples+=1
print('Attain validation',report(rows),flush=True);data={'settings':{'confidence':.25,'imgsz':640,'nms_iou':.7,'matching_iou':.5,'lookalike_iou':.3,'weights_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in weights]},'attain_validation':{'summary':report(rows),'frames':rows}}
rows=[];base=root/'independent/data';examples=0;regressions=0
for image in sorted((base/'images').glob('vlcsnap*.jpg')):
 im=cv2.imread(str(image));h,w=im.shape[:2];gt=[];man=[]
 for line in (base/'labels'/f'{image.stem}.txt').read_text().splitlines():
  q=list(map(float,line.split()));assert len(q)>=9 and len(q)%2==1,(image,line);xs=q[1::2];ys=q[2::2];box=[min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h]
  if int(q[0])==0:gt.append(box)
  elif int(q[0])==2:man.append(box)
 res=evaluate(im,gt,man);rows.append({'image':image.name,'gt_count':len(gt),'manhole_count':len(man),'results':res})
 if res[1]['tp']>res[0]['tp'] and examples<8:
  picture(im,gt,man,res,root/f'independent-640-improved-{examples}.jpg');examples+=1
 if res[1]['tp']<res[0]['tp'] and regressions<4:
  picture(im,gt,man,res,root/f'independent-640-regressed-{regressions}.jpg');regressions+=1
 if len(rows)%250==0:print('independent',len(rows),flush=True)
data['independent_video_frames']={'summary':report(rows),'frames':rows};(root/'evaluation-640.json').write_text(json.dumps(data,indent=2));print('Independent',len(rows),report(rows),flush=True)
