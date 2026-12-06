"""Check regression on the previously inspected BharatPotHole date split."""
from pathlib import Path
import json,sys,cv2,torch
from ultralytics import YOLO
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.run_pothole_detector import merge_predictions
root=Path('runs/cmird');old=Path('runs/bharatpothole');torch.set_num_threads(2);cv2.setNumThreads(1)
models=[YOLO('runs/hrp4k-trial/training/weights/best.pt'),YOLO(str(root/'training/weights/best.pt'))]
rows=json.loads((old/'evaluation.json').read_text())['sets']['bharat_test']['rows']
def iou(a,b):
    v=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return v/max(1e-9,area(a)+area(b)-v)
def score(row,preds,t):
    used=set();p=[q for q in preds if q['confidence']>=t]
    for x in p:
        overlap,j=max(((iou(x['box'],g),j) for j,g in enumerate(row['gt']) if j not in used),default=(0,-1))
        if overlap>=.5:used.add(j)
    return {'tp':len(used),'fp':len(p)-len(used),'fn':len(row['gt'])-len(used)}
for index,row in enumerate(rows):
    im=cv2.imread(str(old/'dataset/images/test'/row['image']));raw=[]
    for model in models:
        res=model.predict(im,imgsz=960,conf=.05,iou=.7,device='cpu',verbose=False)[0]
        raw += [(b.tolist(),float(c)) for b,c in zip(res.boxes.xyxy.cpu().numpy(),res.boxes.conf.cpu().numpy())]
    row['cmird_predictions']=[{'box':list(b),'confidence':c} for b,c in merge_predictions(raw)]
    if (index+1)%100==0:print('Bharat regression frames',index+1,flush=True)
out={}
for t in (.1,.25):
    values=[]
    for k in ('previous','cmird'):
        scores=[score(r,r['predictions'][1] if k=='previous' else r['cmird_predictions'],t) for r in rows]
        values.append({key:sum(x[key] for x in scores) for key in ('tp','fp','fn')})
    out[str(t)]=values
(root/'previous-bharat-regression.json').write_text(json.dumps({'summary':out,'rows':rows},indent=2));print(json.dumps(out,indent=2),flush=True)
