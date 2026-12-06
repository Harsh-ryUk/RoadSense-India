"""Prepare previously unused India RDD frames from already-held-out filename blocks."""
from pathlib import Path
import json,random,xml.etree.ElementTree as ET,hashlib,shutil
import cv2,numpy as np
root=Path('runs/india-recovery');base=Path('runs/rdd2022-india');data=base/'raw/India/train';previous=json.loads((base/'split.json').read_text())['selected'];used={x['image'] for arr in previous.values() for x in arr};testgroups={x['group'] for x in previous['test']};rng=random.Random(603)
def phash(p):
 im=cv2.imread(str(p),0);assert im is not None,p;d=cv2.dct(np.float32(cv2.resize(im,(32,32))))[:8,:8].ravel()[1:];v=0
 for bit in d>np.median(d):v=v<<1|int(bit)
 return v
old=[phash(data/'images'/p) for p in sorted(used)];pool=[]
for xml in sorted((data/'annotations/xmls').glob('*.xml')):
 n=int(xml.stem.split('_')[-1]);im=data/'images'/f'{xml.stem}.jpg'
 if n//100 not in testgroups or im.name in used or not im.exists():continue
 tree=ET.parse(xml).getroot();w=int(tree.findtext('size/width'));h=int(tree.findtext('size/height'));boxes=[]
 for o in tree.findall('object'):
  if o.findtext('name')!='D40':continue
  b=o.find('bndbox');x1=max(0,float(b.findtext('xmin')));y1=max(0,float(b.findtext('ymin')));x2=min(w,float(b.findtext('xmax')));y2=min(h,float(b.findtext('ymax')))
  if x2>x1 and y2>y1:boxes.append([x1,y1,x2,y2])
 v=phash(im)
 if any((v^o).bit_count()<=6 for o in old):continue
 pool.append((im,w,h,boxes,v))
print('eligible',len(pool),'positive',sum(bool(x[3]) for x in pool),flush=True)
pos=[x for x in pool if x[3]];neg=[x for x in pool if not x[3]];rng.shuffle(pos);rng.shuffle(neg);chosen=[]
for candidates in (pos,neg):
 count=0
 for row in candidates:
  if any((row[4]^v[4]).bit_count()<=6 for v in chosen):continue
  chosen.append(row);count+=1
  if count==50:break
 if count<50:raise RuntimeError('Not enough near-duplicate-filtered images')
out=root/'india_extra';(out/'images').mkdir(parents=True,exist_ok=True);(out/'labels').mkdir(parents=True,exist_ok=True);records=[]
for im,w,h,boxes,_ in chosen:
 shutil.copy2(im,out/'images'/im.name);lines=[]
 for x1,y1,x2,y2 in boxes:lines.append(f'0 {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
 (out/'labels'/f'{im.stem}.txt').write_text(''.join(lines));records.append({'image':im.name,'group':int(im.stem.split('_')[-1])//100,'boxes':len(boxes),'sha256':hashlib.sha256(im.read_bytes()).hexdigest()})
(out/'manifest.json').write_text(json.dumps({'source':'RDD2022 India public train release','note':'Previously unselected numeric test blocks, pHash >6 to previously selected images; not independently verified drive IDs','seed':603,'records':records},indent=2));print('selected',len(records),'boxes',sum(x['boxes'] for x in records),flush=True)
