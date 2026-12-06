"""Compare fixed ensembles on BharatPotHole's date-held-out frames and checks."""
from pathlib import Path
import sys,json,hashlib,cv2,torch,numpy as np
from ultralytics import YOLO
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));from scripts.run_pothole_detector import merge_predictions
root=Path('runs/bharatpothole');torch.set_num_threads(2);cv2.setNumThreads(1);paths=[Path('runs/hrp4k-trial/training/weights/best.pt'),Path('runs/india-recovery/training/weights/best.pt'),root/'training/weights/best.pt'];models=[YOLO(str(p)) for p in paths];thresholds=[.1,.25];selected_clip='20250530165658_0060'
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def infer(im):
 raw=[]
 for m in models:
  result=m.predict(im,imgsz=960,conf=.05,iou=.7,device='cpu',verbose=False)[0];raw.append([{'box':[float(x) for x in b],'confidence':float(c)} for b,c in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())])
 pairs=[]
 for i in (1,2):
  merged=merge_predictions([(p['box'],p['confidence']) for j in (0,i) for p in raw[j]]);pairs.append([{'box':list(b),'confidence':float(c)} for b,c in merged])
 return pairs
def score(gt,preds,t):
 used=set();filtered=[p for p in preds if p['confidence']>=t]
 for b in filtered:
  v,i=max(((iou(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i)
 return {'tp':len(used),'fp':len(filtered)-len(used),'fn':len(gt)-len(used),'matched':sorted(used)}
def totals(rows,t):
 result=[]
 for i in (0,1):
  s=[score(r['gt'],r['predictions'][i],t) for r in rows];v={k:sum(x[k] for x in s) for k in ('tp','fp','fn')};v['precision']=v['tp']/max(1,v['tp']+v['fp']);v['recall']=v['tp']/max(1,v['tp']+v['fn']);result.append(v)
 return result
def panels(im,r,t=.1):
 out=[]
 for i in (0,1):
  x=im.copy();h,w=x.shape[:2];th=max(2,round(w/400))
  for b in r['gt']:cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),th)
  for pred in r['predictions'][i]:
   if pred['confidence']>=t:
    b=pred['box'];cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),th)
  x=cv2.resize(x,(640,640));tile=np.zeros((700,640,3),np.uint8);tile[60:]=x;cv2.putText(tile,('BEFORE' if i==0 else 'AFTER')+' | orange: model | green: dataset label',(8,24),0,.48,(255,255,255),1);cv2.putText(tile,'Sampled dataset frames; not continuous video',(8,46),0,.45,(0,220,255),1);out.append(tile)
 return np.hstack(out)
report={'settings':{'confidence_thresholds':thresholds,'imgsz':960,'match_iou':.5,'nms_iou':.7,'source':'BharatPotHole, author YOLO labels','model_order':['prior ensemble','expanded-data ensemble'],'checkpoint_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],'selected_clip_before_inference':selected_clip},'sets':{}}
manifest=json.loads((root/'manifest.json').read_text())['records'];lookup={x['file']:x for x in manifest if x['split']=='test'};rows=[];idir=root/'dataset/images/test';ldir=root/'dataset/labels/test'
for p in sorted(idir.glob('*.jpg')):
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for line in (ldir/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 meta=lookup[p.name];rows.append({'image':p.name,'day':meta['day'],'clip':meta['clip'],'frame':meta['frame'],'gt':gt,'predictions':infer(im)})
 if len(rows)%100==0:print('Bharat test',len(rows),flush=True)
report['sets']['bharat_test']={'summary':{str(t):totals(rows,t) for t in thresholds},'rows':rows};print('Bharat',report['sets']['bharat_test']['summary'],flush=True)
# Select the example clip before inference; images remain a sampled slideshow.
clip=sorted([r for r in rows if r['clip']==selected_clip],key=lambda r:r['frame']);assert clip
writer=cv2.VideoWriter(str(root/'heldout-sampled-before-after.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2,(1280,700));assert writer.isOpened()
for r in clip:
 sheet=panels(cv2.imread(str(idir/r['image'])),r);cv2.putText(sheet,f"frame {r['frame']:03d}",(990,46),0,.5,(0,220,255),1);writer.write(sheet)
writer.release();print('slideshow frames',len(clip),flush=True)
# Keep one improved and one regressed example, when they exist.
for relation in ('improved','regressed'):
 for r in rows:
  a=score(r['gt'],r['predictions'][0],.1);b=score(r['gt'],r['predictions'][1],.1)
  if (relation=='improved' and b['tp']>a['tp']) or (relation=='regressed' and b['tp']<a['tp']):
   cv2.imwrite(str(root/f'test-{relation}.jpg'),panels(cv2.imread(str(idir/r['image'])),r));break
extra=Path('runs/india-recovery/india_extra');rows2=[]
for p in sorted((extra/'images').glob('*.jpg')):
 im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
 for line in (extra/'labels'/f'{p.stem}.txt').read_text().splitlines():
  _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
 rows2.append({'image':p.name,'gt':gt,'predictions':infer(im)})
report['sets']['india_extra']={'summary':{str(t):totals(rows2,t) for t in thresholds},'rows':rows2};print('India extra',report['sets']['india_extra']['summary'],flush=True)
patch=json.load(open('runs/hrp4k-trial/patch-manifest.json'))['records'];prows=[]
for r in patch:
 im=cv2.imread(str(Path('runs/hrp4k-trial/patches')/r['file_name']));gt=[]
 for box,category in zip(r['objects']['bbox'],r['objects']['categories']):
  if category in (5,6):x,y,w,h=box;gt.append([x,y,x+w,y+h])
 prows.append({'image':r['file_name'],'patches':gt,'predictions':infer(im)})
ps={}
for t in thresholds:
 vals=[]
 for i in (0,1):
  alerts=sum(any(q['confidence']>=t for q in row['predictions'][i]) for row in prows);fp=sum(1 for row in prows for p in row['predictions'][i] if p['confidence']>=t);hits=sum(max((iou(p['box'],b) for b in row['patches']),default=0)>=.3 for row in prows for p in row['predictions'][i] if p['confidence']>=t);vals.append({'images_with_alert':alerts,'candidate_boxes':fp,'patch_overlaps':hits})
 ps[str(t)]=vals
report['sets']['patch_check']={'summary':ps,'rows':prows};(root/'evaluation.json').write_text(json.dumps(report,indent=2));print('patch',ps,flush=True)
