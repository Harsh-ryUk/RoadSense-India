"""Select an ensemble and per-model thresholds using validation only."""
from pathlib import Path
import itertools,json
root=Path('runs/india-recovery');d=json.loads((root/'validation.json').read_text());thresholds=d['settings']['candidate_thresholds']
def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));area=lambda x:max(0,x[2]-x[0])*max(0,x[3]-x[1]);return inter/max(1e-9,area(a)+area(b)-inter)
def merge(pred,model_ids,ts):
 p=sorted([b for i,t in zip(model_ids,ts) for b in pred[i] if b['confidence']>=t],key=lambda b:-b['confidence']);out=[]
 for b in p:
  if all(iou(b['box'],x['box'])<=.7 for x in out):out.append(b)
 return out
def score(gt,p):
 used=set()
 for b in p:
  v,i=max(((iou(b['box'],g),i) for i,g in enumerate(gt) if i not in used),default=(0,-1))
  if v>=.5:used.add(i)
 return {'tp':len(used),'fp':len(p)-len(used),'fn':len(gt)-len(used),'alert':int(bool(p))}
candidates=[]
for other in [0,2]:
 ids=[1,other]
 for ta,tb in itertools.product(thresholds,repeat=2):
  sets={}
  for name,s in d['sets'].items():
   rr=[score(r['gt'],merge(r['predictions'],ids,[ta,tb])) for r in s['rows']];sets[name]={k:sum(x[k] for x in rr) for k in ('tp','fp','fn','alert')}
  tp=sets['india']['tp']+sets['hrp']['tp'];fp=sum(x['fp'] for x in sets.values());precision=tp/max(1,tp+fp);eligible=precision>=.25 and sets['patch']['alert']<=4
  candidates.append({'models':ids,'thresholds':[ta,tb],'sets':sets,'tp':tp,'fp':fp,'precision':precision,'eligible':eligible})
eligible=[c for c in candidates if c['eligible']];assert eligible
best=max(eligible,key=lambda c:(c['tp'],c['precision'],sum(c['thresholds'])))
(root/'ensemble-selection.json').write_text(json.dumps({'rule':'maximize validation India+HRP matched boxes subject to precision >= 0.25 and <=4/20 patch-only images with alerts; ties higher precision then threshold','selected':best,'candidates':candidates},indent=2));print(json.dumps(best,indent=2))
