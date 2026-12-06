"""Extract fixed archive-order samples from official HRP4K partitions."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib,json,struct,zlib,zipfile,requests
from range_reader import RangeReader
root=Path('runs/hrp4k-trial');url='https://zenodo.org/api/records/17522874/files/HRP4K.zip/content';ranges={'train':[(100,150),(900,950),(1800,1850)],'valid':[(100,130),(600,630)],'test':[(100,150),(600,650)]};groups=[];records=[]
with RangeReader(url) as remote,zipfile.ZipFile(remote) as archive:
 entries=archive.infolist()
 for split,blocks in ranges.items():
  coco=json.loads(archive.read(f'HRP4K/{split}.json'));images={x['file_name']:x for x in coco['images']};ann={}
  for a in coco['annotations']:ann.setdefault(a['image_id'],[]).append(a)
  available=[x for x in entries if x.filename.startswith(f'HRP4K/{split}/images/') and x.filename.endswith('.jpg')]
  for lo,hi in blocks:
   batch=available[lo:hi];start=batch[0].header_offset;end=available[hi].header_offset-1
   groups.append({'split':split,'start':start,'end':end,'items':[(x,images[x.filename.split('/')[-1]],ann) for x in batch]})
def download(g):
 key=f"{g['split']}-{g['start']}-{g['end']}";p=root/'ranges'/f'{key}.bin';p.parent.mkdir(parents=True,exist_ok=True);size=g['end']-g['start']+1
 if not p.exists() or p.stat().st_size!=size:
  with requests.get(url,headers={'Range':f"bytes={g['start']}-{g['end']}"},stream=True,timeout=(30,300)) as response:
   response.raise_for_status()
   if response.status_code!=206 or response.headers.get('Content-Range','').split('/')[0]!=f"bytes {g['start']}-{g['end']}":raise IOError('Incorrect archive byte-range response')
   temp=p.with_suffix('.part')
   with temp.open('wb') as out:
    for chunk in response.iter_content(1024*1024):out.write(chunk)
   if temp.stat().st_size!=size:raise IOError('Incomplete archive range')
   temp.replace(p)
 print('downloaded',g['split'],len(g['items']),'images',flush=True);return g,p
with ThreadPoolExecutor(max_workers=4) as pool:
 for future in as_completed([pool.submit(download,g) for g in groups]):
  g,part=future.result()
  with part.open('rb') as f:
   for entry,image,ann in g['items']:
    f.seek(entry.header_offset-g['start']);header=f.read(30);sig,ver,flag,method,tm,dt,crc,cs,us,nlen,elen=struct.unpack('<IHHHHHIIIHH',header)
    if sig!=0x04034b50 or flag&1:raise ValueError('Invalid or encrypted ZIP entry')
    f.seek(nlen+elen,1);packed=f.read(entry.compress_size)
    data=packed if method==0 else zlib.decompress(packed,-15) if method==8 else None
    if data is None or len(data)!=entry.file_size or zlib.crc32(data)&0xffffffff!=entry.CRC:raise IOError('ZIP entry integrity failure: '+entry.filename)
    split=g['split'];s='val' if split=='valid' else split;imgdir=root/'dataset/images'/s;labdir=root/'dataset/labels'/s;imgdir.mkdir(parents=True,exist_ok=True);labdir.mkdir(parents=True,exist_ok=True);out=imgdir/image['file_name'];out.write_bytes(data);lines=[]
    for a in ann.get(image['id'],[]):
     x,y,w,h=a['bbox'];iw=image['width'];ih=image['height'];assert w>0 and h>0 and x>=0 and y>=0 and x+w<=iw+1 and y+h<=ih+1
     lines.append(f'0 {(x+w/2)/iw:.8f} {(y+h/2)/ih:.8f} {w/iw:.8f} {h/ih:.8f}\n')
    (labdir/(out.stem+'.txt')).write_text(''.join(lines));records.append({'split':split,'file':out.name,'boxes':len(lines),'sha256':hashlib.sha256(data).hexdigest(),'zip_crc32':f'{entry.CRC:08x}'})
for split in ranges:print(split,Counter('positive' if r['boxes'] else 'negative' for r in records if r['split']==split),flush=True)
(root/'dataset/data.yaml').write_text(f'path: "{(root/"dataset").resolve()}"\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pothole\n')
(root/'manifest.json').write_text(json.dumps({'source':'https://doi.org/10.5281/zenodo.17522874','sampling':'fixed archive-order position blocks selected before inference','ranges':ranges,'source_split':'publisher states video-level split; reindexed filenames omit original video IDs','archive_train_images_present':2286,'archive_train_images_declared':4203,'records':records},indent=2))
