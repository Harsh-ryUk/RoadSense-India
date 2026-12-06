"""Build a locally reproducible Attain pothole dataset with patch metadata."""
from pathlib import Path
from collections import Counter,defaultdict
import json,random,shutil,xml.etree.ElementTree as ET
import cv2,numpy as np
root=Path('runs/attain-human'); source=root/'raw/Attain/Attain'; output=root/'dataset'; records=[]
for part in ('Attain_SMP_WS_V1.0','Attain_SMP_WS_V2.0'):
 base=source/part
 for image in sorted((base/'Images').glob('*.jpg')):
  im=cv2.imread(str(image)); assert im is not None,image
  h,w=im.shape[:2]; gt={'pothole':[],'patch':[]}; labeldir=base/'Labels'
  if 'V1' in part:
   lab=labeldir/(image.stem+'.txt'); assert lab.exists(),lab
   for line in lab.read_text().splitlines():
    a=list(map(float,line.split())); assert len(a)>=5 and (len(a)==5 or len(a)%2==1),(lab,line)
    cls=int(a[0]); typ='pothole' if cls in (11,12) else 'patch' if cls==10 else None
    if typ:
     if len(a)==5:
      _,x,y,bw,bh=a;gt[typ].append([(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h])
     else:
      xs=a[1::2];ys=a[2::2];gt[typ].append([min(xs)*w,min(ys)*h,max(xs)*w,max(ys)*h])
  else:
   lab=labeldir/(image.stem+'.xml'); assert lab.exists(),lab
   for obj in ET.parse(lab).getroot().findall('object'):
    name=obj.findtext('name','').lower();typ='pothole' if name.startswith('pothole') else 'patch' if name.startswith('patch') else None
    if typ:
     box=obj.find('bndbox');gt[typ].append([float(box.findtext(k)) for k in ('xmin','ymin','xmax','ymax')])
  for typ,boxes in gt.items():
   for b in boxes:
    b[0]=max(0,min(w,b[0]));b[2]=max(0,min(w,b[2]));b[1]=max(0,min(h,b[1]));b[3]=max(0,min(h,b[3]));assert b[2]>b[0] and b[3]>b[1],(image,typ,b)
  a=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(32,32)); d=cv2.dct(np.float32(a))[:8,:8].ravel()[1:]; ph=0
  for b in d>np.median(d):ph=(ph<<1)|int(b)
  records.append({'image':str(image),'source_label':str(lab),'size':[w,h],'boxes':gt,'hash':ph,'block':part+':'+str(int(image.stem.split('_')[-1])//25)})
parent=list(range(len(records)))
def find(x):
 while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
 return x
def union(a,b):
 a,b=find(a),find(b)
 if a!=b:parent[b]=a
blocks={}
for i,r in enumerate(records):
 if r['block'] in blocks:union(i,blocks[r['block']])
 else:blocks[r['block']]=i
for i,r in enumerate(records):
 for j in range(i):
  if (r['hash']^records[j]['hash']).bit_count()<=4:union(i,j)
groups=defaultdict(list)
for i,r in enumerate(records):groups[find(i)].append(i)
rng=random.Random(42);gs=list(groups.values());rng.shuffle(gs);target=len(records)*.15;val=set()
for g in gs:
 if len(val)<target:val.update(g)
for i,r in enumerate(records):
 split='val' if i in val else 'train';r['split']=split;r['group']=find(i);del r['hash'];im=Path(r['image']);
 (output/'images'/split).mkdir(parents=True,exist_ok=True);(output/'labels'/split).mkdir(parents=True,exist_ok=True);shutil.copy2(im,output/'images'/split/im.name)
 w,h=r['size'];out=[]
 for x1,y1,x2,y2 in r['boxes']['pothole']:out.append(f'0 {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n')
 (output/'labels'/split/(im.stem+'.txt')).write_text(''.join(out))
for split in ('train','val'):
 d=[r for r in records if r['split']==split];print(split,len(d),'pothole images',sum(bool(r['boxes']['pothole']) for r in d),'patch images',sum(bool(r['boxes']['patch']) for r in d),'pothole boxes',sum(len(r['boxes']['pothole']) for r in d),'patch boxes',sum(len(r['boxes']['patch']) for r in d))
(root/'manifest.json').write_text(json.dumps({'source':'Attain, 10.17632/nykrzdm74f.1','review':'original author human annotation; not newly reviewed','split':'filename blocks of 25 and perceptual hash <=4, source video IDs unknown','seed':42,'records':records},indent=2))
