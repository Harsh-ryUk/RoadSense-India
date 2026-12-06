"""Select additional Indian training frames while protecting previous holdouts."""
from pathlib import Path
import json,random,xml.etree.ElementTree as ET,hashlib,shutil
import cv2,numpy as np
root=Path('runs/india-expansion');base=Path('runs/rdd2022-india');src=base/'raw/India/train';split=json.loads((base/'split.json').read_text())['selected'];train_groups={x['group'] for x in split['train']};old_train={x['image'] for x in split['train']};old_recovery={Path(p).name for p in json.loads(Path('runs/india-recovery/selection.json').read_text())['train_paths'] if '/rdd2022-india/' in p};held={x['image'] for name in ('val','test') for x in split[name]};extra=json.loads(Path('runs/india-recovery/india_extra/manifest.json').read_text())['records'];held.update(x['image'] for x in extra)
def phash(p):
 im=cv2.imread(str(p),0);assert im is not None,p;d=cv2.dct(np.float32(cv2.resize(im,(32,32))))[:8,:8].ravel()[1:];v=0
 for b in d>np.median(d):v=(v<<1)|int(b)
 return v
holdhash=[phash(src/'images'/name) for name in sorted(held)];rows=[];rejected=0
for xml in sorted((src/'annotations/xmls').glob('*.xml')):
 group=int(xml.stem.split('_')[-1])//100;im=src/'images'/f'{xml.stem}.jpg'
 if group not in train_groups or not im.exists():continue
 tree=ET.parse(xml).getroot();w=int(tree.findtext('size/width'));h=int(tree.findtext('size/height'));boxes=[]
 for o in tree.findall('object'):
  if o.findtext('name')!='D40':continue
  b=o.find('bndbox');x1=max(0,float(b.findtext('xmin')));y1=max(0,float(b.findtext('ymin')));x2=min(w,float(b.findtext('xmax')));y2=min(h,float(b.findtext('ymax')))
  if x2>x1 and y2>y1:boxes.append([x1,y1,x2,y2])
 ph=phash(im)
 if any((ph^v).bit_count()<=6 for v in holdhash):rejected+=1;continue
 rows.append((im,w,h,boxes,group))
rng=random.Random(20261206);positive=[x for x in rows if x[3]];negative=[x for x in rows if not x[3]];rng.shuffle(positive);rng.shuffle(negative);print('eligible',len(positive),len(negative),'filtered near holdouts',rejected,flush=True)
count=min(900,len(positive),len(negative));assert count>=500, count;chosen=positive[:count]+negative[:count];out=root/'dataset';(out/'images/train').mkdir(parents=True,exist_ok=True);(out/'labels/train').mkdir(parents=True,exist_ok=True);records=[]
for im,w,h,boxes,group in chosen:
 shutil.copy2(im,out/'images/train'/im.name);lines=[]
 for x1,y1,x2,y2 in boxes:lines.append(f'0 {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
 (out/'labels/train'/f'{im.stem}.txt').write_text(''.join(lines));records.append({'image':im.name,'group':group,'boxes':len(boxes),'sha256':hashlib.sha256(im.read_bytes()).hexdigest(),'in_prior_rdd_train':im.name in old_train,'in_prior_recovery_train':im.name in old_recovery})
assert not {x['image'] for x in records}&held
(root/'manifest.json').write_text(json.dumps({'source':'RDD2022 India; publisher public training release','seed':20261206,'description':'training filename blocks, pHash >6 from earlier validation/test and extra India checks; groups are not verified drive IDs','holdout_exclusion_count':len(held),'near_holdout_rejected':rejected,'records':records},indent=2));print('selected',len(records),'positives',count,'previous recovery overlap',sum(x['in_prior_recovery_train'] for x in records),flush=True)
