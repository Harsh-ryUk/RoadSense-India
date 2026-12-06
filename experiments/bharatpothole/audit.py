"""Audit BharatPotHole source video IDs, annotations and publisher split leakage."""
from pathlib import Path
import collections,hashlib,json,re
root=Path('runs/bharatpothole');base=root/'raw/BharatPotHole/BharatPotHole';rows=[];errors=[]
for split in ('train','valid','test'):
 for p in sorted((base/split/'images').glob('*.jpg')):
  n=p.name;clip=n.split('_frame_',1)[0];m=re.search(r'_frame_(\d+)',n);date=re.match(r'(20\d{6})\d{6}_\d+$',clip);signal=re.match(r'signal-(20\d\d)-(\d\d)-(\d\d)-\d{6}(?:_\d+)?$',clip)
  day=date.group(1) if date else ''.join(signal.groups()) if signal else None
  if not (m and day):errors.append({'image':str(p),'issue':'unrecognized source ID'});continue
  label=base/split/'labels'/f'{p.stem}.txt';boxes=[]
  if not label.exists():errors.append({'image':str(p),'issue':'missing label'});continue
  for line in label.read_text().splitlines():
   try:
    values=list(map(float,line.split()));c=values[0]
    if len(values)==5:
     _,x,y,w,h=values
    elif len(values)>=7 and len(values)%2==1:
     xs=values[1::2];ys=values[2::2]
     if any(v<0 or v>1 for v in xs+ys):raise ValueError('invalid polygon')
     x=(min(xs)+max(xs))/2;y=(min(ys)+max(ys))/2;w=max(xs)-min(xs);h=max(ys)-min(ys)
    else:raise ValueError('invalid label length')
    if c!=0 or not (0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1 and x-w/2>=-1e-5 and y-h/2>=-1e-5 and x+w/2<=1+1e-5 and y+h/2<=1+1e-5):raise ValueError('invalid class or box')
    boxes.append([x,y,w,h])
   except ValueError:errors.append({'image':str(p),'issue':'invalid label','line':line});boxes=None;break
  if boxes is None:continue
  rows.append({'image':str(p),'label':str(label),'publisher_split':split,'day':day,'clip':clip,'frame':int(m.group(1)),'frame_key':f'{clip}:{int(m.group(1))}','boxes':boxes,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
byclip=collections.defaultdict(set);byframe=collections.defaultdict(set);byhash=collections.defaultdict(set)
for r in rows:
 byclip[r['clip']].add(r['publisher_split']);byframe[r['frame_key']].add(r['publisher_split']);byhash[r['sha256']].add(r['publisher_split'])
summary={'images_accepted':len(rows),'invalid_or_unrecognized':len(errors),'days':dict(collections.Counter(r['day'] for r in rows)),'clip_count':len(byclip),'unique_source_frame_keys':len(byframe),'unique_image_hashes':len(byhash),'source_clips_across_publisher_splits':sum(len(x)>1 for x in byclip.values()),'frame_keys_across_publisher_splits':sum(len(x)>1 for x in byframe.values()),'exact_hashes_across_publisher_splits':sum(len(x)>1 for x in byhash.values()),'errors':errors}
(root/'audit.json').write_text(json.dumps({'summary':summary,'records':rows},indent=2));print(json.dumps(summary,indent=2),flush=True)
