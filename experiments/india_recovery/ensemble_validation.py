"""Compare two-model ensembles on validation predictions only."""
import json
from pathlib import Path
root=Path('runs/india-recovery');data=json.loads((root/'validation.json').read_text());thresholds=data['settings']['candidate_thresholds']
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda q:max(0,q[2]-q[0])*max(0,q[3]-q[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def merged(pred,t):
 boxes=sorted([x for sub in pred for x in sub if x['confidence']>=t],key=lambda x:-x['confidence']);out=[]
 for b in boxes:
  if all(iou(b['box'],q['box'])<=.7 for q in out):out.append(b)
 return out
def score(gt,p):
 used=set()
 for b in p:
  v,i=max(((iou(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i)
 return {'tp':len(used),'fp':len(p)-len(used),'fn':len(gt)-len(used),'alert':int(bool(p))}
summary={}
for pair in [(1,2),(0,1),(0,2)]:
 key=f'{pair[0]}+{pair[1]}';summary[key]={}
 for t in thresholds:
  values={}
  for name,s in data['sets'].items():
   scores=[score(r['gt'],merged([r['predictions'][i] for i in pair],t)) for r in s['rows']];values[name]={k:sum(x[k] for x in scores) for k in ('tp','fp','fn','alert')}
  summary[key][str(t)]=values
(root/'ensemble-validation.json').write_text(json.dumps({'note':'candidate comparison only on validation data','model_order':['original','china_only','india_recovery'],'iou_nms':.7,'summary':summary},indent=2));print(json.dumps(summary,indent=2))
