"""Evaluate the prior and CMIRD ensembles on an unseen CMIRD video group."""
from pathlib import Path
import hashlib
import json
import os
import sys
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions

root=Path('runs/cmird')
device=os.environ.get('CMIRD_DEVICE','cpu')
paths=[Path('runs/hrp4k-trial/training/weights/best.pt'),Path('runs/bharatpothole/training/weights/best.pt'),root/'training/weights/best.pt']
torch.set_num_threads(2)
cv2.setNumThreads(1)
models=[YOLO(str(p)) for p in paths]
def infer(im):
    raw=[]
    for m in models:
        result=m.predict(im,imgsz=960,conf=.05,iou=.7,device=device,verbose=False)[0]
        raw.append([(b.tolist(),float(c)) for b,c in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())])
    pairs = [merge_predictions(raw[0]+raw[i]) for i in (1,2)]
    pairs.append(raw[2])
    return [[{'box':list(b),'confidence':c} for b,c in pair] for pair in pairs]
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1])
    return inter/max(1e-9,area(a)+area(b)-inter)
def score(row,i,t):
    used=set();preds=[p for p in row['predictions'][i] if p['confidence']>=t]
    for p in preds:
        overlap,j=max(((iou(p['box'],g),j) for j,g in enumerate(row['gt']) if j not in used),default=(0,-1))
        if overlap>=.5: used.add(j)
    return {'tp':len(used),'fp':len(preds)-len(used),'fn':len(row['gt'])-len(used)}
def summary(rows):
    s={}
    for threshold in (.1,.25):
        vals=[]
        for i in (0,1):
            scores=[score(r,i,threshold) for r in rows]
            x={k:sum(q[k] for q in scores) for k in ('tp','fp','fn')}
            x['precision']=x['tp']/max(1,x['tp']+x['fp']);x['recall']=x['tp']/max(1,x['tp']+x['fn'])
            x['no_pothole_label_frames_with_alert']=sum(not row['gt'] and bool([p for p in row['predictions'][i] if p['confidence']>=threshold]) for row in rows)
            vals.append(x)
        s[str(threshold)]=vals
    return s

def labels(p, w,h):
    out=[]
    for line in p.read_text().splitlines():
        _,x,y,bw,bh=map(float,line.split())
        out.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
    return out

def tile(im,row):
    panels=[]
    for i in (0,1):
        x=im.copy()
        for b in row['gt']: cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),2)
        for p in row['predictions'][i]:
            if p['confidence']>=.1:
                b=p['box'];cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),2)
        x=cv2.resize(x,(640,640));panel=np.zeros((700,640,3),np.uint8);panel[60:]=x
        cv2.putText(panel,('BEFORE' if i==0 else 'AFTER')+' | green: label | orange: detection',(8,26),0,.5,(255,255,255),1)
        cv2.putText(panel,'CMIRD test frame | group video_23',(8,48),0,.48,(0,220,255),1);panels.append(panel)
    return np.hstack(panels)

rows=[]
for p in sorted((root/'dataset/images/test').glob('*.jpg')):
    im=cv2.imread(str(p));assert im is not None;h,w=im.shape[:2]
    row={'image':p.name,'gt':labels(root/'dataset/labels/test'/(p.stem+'.txt'),w,h),'predictions':infer(im)}
    rows.append(row)
    if len(rows)%40==0: print('test frames',len(rows),flush=True)
result={'settings':{'confidence':[.1,.25],'match_iou':.5,'nms_iou':.7,'input_size':960,'device':device,'weights_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths], 'test_group':'video_23'},'cmird_test':{'summary':summary(rows),'rows':rows}}
calibration=json.loads((root/'calibration.json').read_text())['chosen']
if calibration:
    index=1 if calibration['mode']=='ensemble' else 2
    scores=[score(row,index,calibration['threshold']) for row in rows]
    result['cmird_test']['calibrated']={'selection':calibration,'test_counts':{k:sum(s[k] for s in scores) for k in ('tp','fp','fn')}}
for direction in ('improved','regressed','extra_alert'):
    for row in rows:
        before=score(row,0,.1);after=score(row,1,.1)
        if (direction=='improved' and after['tp']>before['tp']) or (direction=='regressed' and after['tp']<before['tp']) or (direction=='extra_alert' and after['fp']>before['fp']):
            cv2.imwrite(str(root/f'cmird-{direction}.jpg'),tile(cv2.imread(str(root/'dataset/images/test'/row['image'])),row));break
(root/'evaluation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['cmird_test']['summary'],indent=2),flush=True)
