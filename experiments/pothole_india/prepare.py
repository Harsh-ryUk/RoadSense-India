from pathlib import Path
import hashlib, json, random, shutil, xml.etree.ElementTree as ET
from collections import Counter
root=Path('runs/rdd2022-india'); xmlroot=root/'raw/India/train/annotations/xmls'; source=root/'raw/India/train/images'; dest=root/'dataset'; rng=random.Random(42)
rows=[]
for path in sorted(xmlroot.glob('*.xml')):
 image=source/(path.stem+'.jpg')
 if not image.exists(): continue
 tree=ET.parse(path).getroot(); width=int(tree.findtext('size/width')); height=int(tree.findtext('size/height')); boxes=[]
 for obj in tree.findall('object'):
  if obj.findtext('name')!='D40':continue
  b=obj.find('bndbox'); x1=max(0,float(b.findtext('xmin'))); y1=max(0,float(b.findtext('ymin'))); x2=min(width,float(b.findtext('xmax'))); y2=min(height,float(b.findtext('ymax')))
  if x2>x1 and y2>y1:boxes.append(((x1+x2)/2/width,(y1+y2)/2/height,(x2-x1)/width,(y2-y1)/height))
 group=int(path.stem.split('_')[-1])//100
 rows.append((image,boxes,group))
groups=sorted(set(x[2] for x in rows)); rng.shuffle(groups); n=len(groups); assignments={g:('train' if i<int(n*.70) else 'val' if i<int(n*.85) else 'test') for i,g in enumerate(groups)}
selected={}
for split in ('train','val','test'):
 pool=[r for r in rows if assignments[r[2]]==split]; pos=[r for r in pool if r[1]]; neg=[r for r in pool if not r[1]];rng.shuffle(pos);rng.shuffle(neg)
 limit={'train':700,'val':140,'test':140}[split]; chosen=pos[:limit]+neg[:limit];rng.shuffle(chosen); selected[split]=[]
 for image,boxes,group in chosen:
  (dest/'images'/split).mkdir(parents=True,exist_ok=True);(dest/'labels'/split).mkdir(parents=True,exist_ok=True)
  shutil.copy2(image,dest/'images'/split/image.name)
  (dest/'labels'/split/(image.stem+'.txt')).write_text(''.join('0 '+' '.join(f'{v:.8f}' for v in b)+'\n' for b in boxes))
  selected[split].append({'image':image.name,'group':group,'potholes':len(boxes)})
 print(split,'images',len(chosen),'positive',sum(bool(x[1]) for x in chosen),'boxes',sum(len(x[1]) for x in chosen),'groups',len(set(x[2] for x in chosen)))
(dest/'dataset.yaml').write_text(f'path: "{dest.resolve()}"\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pothole\n')
(root/'split.json').write_text(json.dumps({'seed':42,'grouping':'numeric filename blocks of 100, not verified drive IDs','selected':selected},indent=2))
