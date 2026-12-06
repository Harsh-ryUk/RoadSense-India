"""Choose a candidate operating point on CMIRD validation, before testing."""
from pathlib import Path
import json,os,sys,cv2,torch
from ultralytics import YOLO
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions
root=Path('runs/cmird');torch.set_num_threads(2);cv2.setNumThreads(1)
device=os.environ.get('CMIRD_DEVICE','cpu')
models=[YOLO('runs/hrp4k-trial/training/weights/best.pt'),YOLO('runs/bharatpothole/training/weights/best.pt'),YOLO(str(root/'training/weights/best.pt'))]
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def counts(gt,preds,t):
    used=set();filtered=[(b,c) for b,c in preds if c>=t]
    for b,c in filtered:
        overlap,j=max(((iou(b,g),j) for j,g in enumerate(gt) if j not in used),default=(0,-1))
        if overlap>=.5:used.add(j)
    return len(used),len(filtered)-len(used),len(gt)-len(used)
rows=[]
for p in sorted((root/'dataset/images/val').glob('*.jpg')):
    im=cv2.imread(str(p));h,w=im.shape[:2];gt=[]
    for line in (root/'dataset/labels/val'/(p.stem+'.txt')).read_text().splitlines():
        _,x,y,bw,bh=map(float,line.split());gt.append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
    raw=[]
    for model in models:
        res=model.predict(im,imgsz=960,conf=.05,iou=.7,device=device,verbose=False)[0]
        raw.append([(b.tolist(),float(c)) for b,c in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy())])
    rows.append((gt,merge_predictions(raw[0]+raw[1]),merge_predictions(raw[0]+raw[2]),raw[2]))
    if len(rows)%50==0:print('calibration frames',len(rows),flush=True)
def metrics(index, threshold):
    values=[counts(row[0],row[index],threshold) for row in rows];return {'tp':sum(x[0] for x in values),'fp':sum(x[1] for x in values),'fn':sum(x[2] for x in values)}
baseline=metrics(1,.1);candidates=[]
for mode,index in [('ensemble',2),('candidate_only',3)]:
    for threshold in (.1,.15,.2,.25,.3,.4):candidates.append({'mode':mode,'threshold':threshold,**metrics(index,threshold)})
# Require the candidate to retain at least as many validation matches as before,
# and at least one match; prefer fewer unmatched alerts, then more matches.
qualified=[v for v in candidates if v['tp']>=max(1,baseline['tp'])]
chosen=min(qualified,key=lambda v:(v['fp'],-v['tp'],v['threshold'],v['mode'])) if qualified else None
result={'selection_policy':'minimum unmatched predictions among validation candidates with at least baseline matches and at least one match; then maximum matches; lowest threshold; alphabetical mode','device':device,'baseline':baseline,'baseline_threshold':.1,'candidates':candidates,'chosen':chosen,'validation_group':'video_05','frames':len(rows)}
(root/'calibration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
