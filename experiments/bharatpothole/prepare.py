"""Build date-disjoint, frame-deduplicated BharatPotHole research splits."""
from pathlib import Path
from collections import defaultdict,Counter
import json,random,shutil,cv2,numpy as np
root=Path('runs/bharatpothole');audit=json.loads((root/'audit.json').read_text());groups=defaultdict(list)
for r in audit['records']:groups[r['frame_key']].append(r)
records=[];ambiguous=[]
for key,items in sorted(groups.items()):
 if len({len(x['boxes']) for x in items})>1:ambiguous.append(key);continue
 records.append(sorted(items,key=lambda x:(x['sha256'],x['image']))[0])
def phash(p):
 im=cv2.imread(str(p),0);assert im is not None,p;d=cv2.dct(np.float32(cv2.resize(im,(32,32))))[:8,:8].ravel()[1:];v=0
 for b in d>np.median(d):v=v<<1|int(b)
 return v
for r in records:r['phash']=phash(r['image'])
testday='20250530';valday='20250507';test=[r for r in records if r['day']==testday];val0=[r for r in records if r['day']==valday];train0=[r for r in records if r['day'] not in (testday,valday)]
val=[r for r in val0 if not any((r['phash']^t['phash']).bit_count()<=4 for t in test)];held=test+val
train=[r for r in train0 if not any((r['phash']^t['phash']).bit_count()<=4 for t in held)]
# Round-robin across source clips to reduce dominance by long clips.
def sample(rows,n,seed):
 rng=random.Random(seed);by=defaultdict(list)
 for r in rows:by[r['clip']].append(r)
 for v in by.values():rng.shuffle(v)
 keys=sorted(by);rng.shuffle(keys);out=[]
 while len(out)<n and keys:
  active=[]
  for k in keys:
   if by[k] and len(out)<n:out.append(by[k].pop())
   if by[k]:active.append(k)
  keys=active
 return out
p=sample([r for r in train if r['boxes']],350,41);n=sample([r for r in train if not r['boxes']],350,42);assert len(p)==len(n)==350;selected={'train':p+n,'val':val,'test':test};outroot=root/'dataset';manifest=[]
for name,subset in selected.items():
 (outroot/'images'/name).mkdir(parents=True,exist_ok=True);(outroot/'labels'/name).mkdir(parents=True,exist_ok=True)
 for r in subset:
  src=Path(r['image']);dest=outroot/'images'/name/src.name;shutil.copy2(src,dest);(outroot/'labels'/name/f'{dest.stem}.txt').write_text(''.join('0 '+' '.join(f'{v:.9f}' for v in box)+'\n' for box in r['boxes']))
  manifest.append({k:r[k] for k in ['publisher_split','day','clip','frame','frame_key','sha256','boxes']}|{'split':name,'file':dest.name})
for a,b in [('train','val'),('train','test'),('val','test')]:
 assert {r['day'] for r in selected[a]}.isdisjoint(r['day'] for r in selected[b]);assert {r['sha256'] for r in selected[a]}.isdisjoint(r['sha256'] for r in selected[b])
counts={name:{'images':len(v),'positive_images':sum(bool(r['boxes']) for r in v),'boxes':sum(len(r['boxes']) for r in v),'clips':len({r['clip'] for r in v}),'days':sorted({r['day'] for r in v})} for name,v in selected.items()}
(root/'manifest.json').write_text(json.dumps({'source':'https://www.kaggle.com/datasets/surbhisaswatimohanty/bharatpothole','split':'inferred filename recording date; not independently verified journey IDs','test_day':testday,'validation_day':valday,'ambiguous_frame_groups_excluded':len(ambiguous),'train_near_holdout_excluded':len(train0)-len(train),'validation_near_test_excluded':len(val0)-len(val),'counts':counts,'records':manifest},indent=2));print(json.dumps({'counts':counts,'ambiguous':len(ambiguous),'near_holdout_removed':len(train0)-len(train),'val_near_test_removed':len(val0)-len(val)},indent=2),flush=True)
