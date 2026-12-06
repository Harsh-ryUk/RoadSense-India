"""Evaluate a frozen candidate with thresholds chosen only on validation."""
from pathlib import Path
import hashlib
import json
import os
import sys
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions

root=Path('runs/cmird-gpu'); source=Path('runs/cmird');device=os.environ.get('CMIRD_DEVICE','mps')
weights=[Path('runs/hrp4k-trial/training/weights/best.pt'),source/'training/weights/best.pt',root/'training/weights/best.pt']
models=[YOLO(str(w)) for w in weights]
cv2.setNumThreads(1);torch.set_num_threads(2)
def iou(a,b):
    v=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1]);return v/max(1e-9,area(a)+area(b)-v)
def infer(im):
    outputs=[]
    for model in models:
        r=model.predict(im,imgsz=960,conf=.02,iou=.7,device=device,verbose=False)[0]
        outputs.append([(box.tolist(),float(conf)) for box,conf in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy())])
    return [[{'box':b,'confidence':c} for b,c in merge_predictions(outputs[0]+outputs[i])] for i in (1,2)]
def score(row,index,threshold,match_iou=.5):
    used=set();pred=[p for p in row['predictions'][index] if p['confidence']>=threshold]
    for p in pred:
        overlap,j=max(((iou(p['box'],g),j) for j,g in enumerate(row['gt']) if j not in used),default=(0,-1))
        if overlap>=match_iou:used.add(j)
    return {'tp':len(used),'fp':len(pred)-len(used),'fn':len(row['gt'])-len(used)}
def summary(rows,index,threshold,match_iou=.5):
    scores=[score(row,index,threshold,match_iou) for row in rows];x={k:sum(s[k] for s in scores) for k in ('tp','fp','fn')};x['precision']=x['tp']/max(1,x['tp']+x['fp']);x['recall']=x['tp']/max(1,x['tp']+x['fn']);x['f1']=2*x['tp']/max(1,2*x['tp']+x['fp']+x['fn']);x['no_label_frames_with_alert']=sum(not r['gt'] and any(p['confidence']>=threshold for p in r['predictions'][index]) for r in rows);return x

def evaluate(split):
    rows=[]
    for p in sorted((source/'dataset/images'/split).glob('*.jpg')):
        im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
        for line in (source/'dataset/labels'/split/(p.stem+'.txt')).read_text().splitlines():
            _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
        rows.append({'image':p.name,'gt':gt,'predictions':infer(im)})
        if len(rows)%50==0:print(split,len(rows),flush=True)
    return rows

thresholds=(.05,.075,.1,.15,.2,.25)
val=evaluate('val')
val_metrics={str(t):summary(val,1,t) for t in thresholds}
# Fixed candidate grid and tie break; no test-set information is used.
valid=[(t,val_metrics[str(t)]) for t in thresholds if val_metrics[str(t)]['tp']>0]
chosen=max(valid,key=lambda a:(a[1]['f1'],a[1]['recall'],-a[0]))[0] if valid else None
val_report={'metrics':val_metrics,'baseline_0.1':summary(val,0,.1),'chosen_threshold':chosen,'policy':'max F1 on validation among fixed thresholds with at least one match; ties prefer recall then lower threshold','weights_sha256':[hashlib.sha256(p.read_bytes()).hexdigest() for p in weights], 'device':device}
(root/'validation.json').write_text(json.dumps(val_report,indent=2));print('validation',json.dumps(val_report),flush=True)
rows=evaluate('test')
report={'settings':{'device':device,'imgsz':960,'match_iou':.5,'nms_iou':.7,'weights_sha256':val_report['weights_sha256'],'test_group':'video_23','test_previously_inspected':True},'threshold_0.1':{'before':summary(rows,0,.1),'after':summary(rows,1,.1)},'threshold_0.05':{'before':summary(rows,0,.05),'after':summary(rows,1,.05)},'diagnostic_iou_0.25':{'before':summary(rows,0,.1,.25),'after':summary(rows,1,.1,.25)},'val_selected':({'threshold':chosen,'after':summary(rows,1,chosen)} if chosen is not None else None),'rows':rows}
(root/'evaluation.json').write_text(json.dumps(report,indent=2));print('test',json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2),flush=True)

# Also check the previously inspected BharatPotHole date split. Both models
# are re-inferred on the same device, rather than mixing cached CPU results.
bharat=Path('runs/bharatpothole')
previous_rows=json.loads((bharat/'evaluation.json').read_text())['sets']['bharat_test']['rows']
regression=[]
for i,previous in enumerate(previous_rows):
    im=cv2.imread(str(bharat/'dataset/images/test'/previous['image']))
    regression.append({'image':previous['image'],'gt':previous['gt'],'predictions':infer(im)})
    if (i+1)%100==0: print('bharat regression',i+1,flush=True)
regression_report={'note':'previously inspected test data, not an independent final evaluation','threshold_0.1':{'before':summary(regression,0,.1),'after':summary(regression,1,.1)},'rows':regression}
(root/'bharat-regression.json').write_text(json.dumps(regression_report,indent=2))
print('bharat regression',json.dumps(regression_report['threshold_0.1']),flush=True)

def panel(row):
    im=cv2.imread(str(source/'dataset/images/test'/row['image']));tiles=[]
    for i in (0,1):
        x=im.copy()
        for b in row['gt']:cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),3)
        for p in row['predictions'][i]:
            if p['confidence']>=.1:
                b=p['box'];cv2.rectangle(x,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),3)
        h,w=x.shape[:2];x=cv2.resize(x,(640,round(h*640/w)));tile=np.zeros((440,640,3),np.uint8);tile[80:80+x.shape[0]]=x
        cv2.putText(tile,('BEFORE' if i==0 else 'AFTER')+' | green: label | orange: detection',(8,26),0,.5,(255,255,255),1)
        cv2.putText(tile,'Same held-out CMIRD frames | confidence 0.10',(8,49),0,.43,(0,220,255),1);tiles.append(tile)
    return np.hstack(tiles)
for name,filterfn in [
    ('more-matches',lambda a,b: b['tp']>a['tp']),
    ('more-alerts',lambda a,b: b['fp']>a['fp']),
    ('missed',lambda a,b: b['fn']>0 and b['tp']==0),
]:
    options=[r for r in rows if filterfn(score(r,0,.1),score(r,1,.1))]
    if options:
        if name=='more-matches': options.sort(key=lambda r:score(r,1,.1)['tp']-score(r,0,.1)['tp'],reverse=True)
        cv2.imwrite(str(root/f'{name}.jpg'),panel(options[0]))
