"""Calibrate confidence solely on HRP4K, India, and patch validation samples."""
from pathlib import Path
import json,random,cv2,torch
from ultralytics import YOLO
root=Path('runs/india-recovery');torch.set_num_threads(2);cv2.setNumThreads(1)
models=[YOLO('runs/attain-human/training/weights/best.pt'),YOLO('runs/hrp4k-trial/training/weights/best.pt'),YOLO(str(root/'training/weights/best.pt'))]
ind=Path('runs/rdd2022-india/dataset');pool=sorted((ind/'images/val').glob('*.jpg'));pos=[p for p in pool if (ind/'labels/val'/f'{p.stem}.txt').read_text().strip()];neg=[p for p in pool if not (ind/'labels/val'/f'{p.stem}.txt').read_text().strip()];rng=random.Random(42);rng.shuffle(pos);rng.shuffle(neg)
m=json.loads(Path('runs/attain-human/manifest.json').read_text())['records'];patch=[Path('runs/attain-human/dataset/images/val')/Path(x['image']).name for x in m if x['split']=='val' and x['boxes']['patch'] and not x['boxes']['pothole']]
sets={'india':pos[:50]+neg[:50],'hrp':sorted(Path('runs/hrp4k-trial/dataset/images/val').glob('*.jpg')),'patch':patch}
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def score(gt,pred,t):
 used=set();tp=0;pred=[b for b in pred if b['confidence']>=t]
 for b in pred:
  v,i=max(((iou(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:tp+=1;used.add(i)
 return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp,'alert':int(bool(pred))}
thresholds=[.10,.15,.20,.25];report={'settings':{'image_size':960,'nms_iou':.7,'match_iou':.5,'candidate_thresholds':thresholds,'selection_rule':'maximize validation true positives at precision >= 0.25 and at most 4/20 patch images with any alert; if none meets, use 0.25'},'sets':{}}
for name,files in sets.items():
 rows=[]
 for p in files:
  im=cv2.imread(str(p));assert im is not None,p;h,w=im.shape[:2];lab=p.parent.parent.parent/'labels'/p.parent.name/f'{p.stem}.txt';gt=[]
  for l in lab.read_text().splitlines():
   _,x,y,bw,bh=map(float,l.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
  pred=[]
  for model in models:
   r=model.predict(im,imgsz=960,conf=.03,iou=.7,device='cpu',verbose=False)[0];pred.append([{'box':[float(x) for x in b],'confidence':float(c)} for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())])
  rows.append({'file':str(p),'gt':gt,'predictions':pred})
 summary={}
 for t in thresholds:
  summary[str(t)]=[]
  for model in range(3):
   s=[score(r['gt'],r['predictions'][model],t) for r in rows];summary[str(t)].append({k:sum(x[k] for x in s) for k in ('tp','fp','fn','alert')})
 report['sets'][name]={'summary':summary,'rows':rows};print(name,len(rows),summary,flush=True)
choices=[]
for t in thresholds:
 a=report['sets']['india']['summary'][str(t)][2];b=report['sets']['hrp']['summary'][str(t)][2];p=report['sets']['patch']['summary'][str(t)][2];tp=a['tp']+b['tp'];fp=a['fp']+b['fp']+p['fp'];precision=tp/max(1,tp+fp)
 if precision>=.25 and p['alert']<=4:choices.append((tp,precision,t))
report['selected_threshold']=max(choices)[2] if choices else .25;print('selected threshold',report['selected_threshold'],flush=True);(root/'validation.json').write_text(json.dumps(report,indent=2))
