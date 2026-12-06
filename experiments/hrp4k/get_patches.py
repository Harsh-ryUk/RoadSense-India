"""Extract human-reviewed SVRDD test images labeled with patches but no potholes."""
from pathlib import Path
import hashlib,json,zipfile
from range_reader import RangeReader
root=Path('runs/hrp4k-trial');url='https://huggingface.co/datasets/ShuoZheLi/SVRDD_YOLO/resolve/main/test.zip';rows=[json.loads(x) for x in (root/'svrdd-metadata.jsonl').read_text().splitlines()];byname={x['file_name']:x for x in rows};out=[]
with RangeReader(url) as remote,zipfile.ZipFile(remote) as archive:
 selected=[]
 for region in sorted(set(x['region'] for x in rows)):
  eligible=[e for e in archive.infolist() if e.filename in byname and byname[e.filename]['region']==region and any(i in (5,6) for i in byname[e.filename]['objects']['categories']) and 3 not in byname[e.filename]['objects']['categories']]
  assert len(eligible)>=10,(region,len(eligible));selected+=eligible[:10]
 for e in sorted(selected,key=lambda x:x.header_offset):
  r=byname[e.filename];p=root/'patches'/e.filename;p.parent.mkdir(parents=True,exist_ok=True);data=archive.read(e);p.write_bytes(data);r['sha256']=hashlib.sha256(data).hexdigest();out.append(r)
  if len(out)%10==0:print('patch images',len(out),flush=True)
(root/'patch-manifest.json').write_text(json.dumps({'source':'https://doi.org/10.5281/zenodo.10100129','license':'CC BY 4.0; source notes Baidu Maps terms','selection':'first ten archive-order human-annotated patch-only images in each of five districts from the published test zip','records':out},indent=2))
