import json,requests,concurrent.futures,time
from pathlib import Path
p=Path('runs/rdd2022-india'); d=json.loads((p/'genova_annotations.json').read_text()); imgs={i['id']:i for i in d['images']}; ids={a['image_id'] for a in d['annotations'] if a['category_id']==3}; selected=[imgs[i] for i in sorted(ids)]; print('pothole frames',len(selected),flush=True)
def fetch(i):
 dest=p/'genova'/i['file_name'];dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists() and dest.stat().st_size>1000:return i['id']
 url='https://huggingface.co/datasets/STAM/genova-road-damage/resolve/main/'+i['file_name']; r=requests.get(url,timeout=90);r.raise_for_status();dest.write_bytes(r.content);return i['id']
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as e:
 for n,i in enumerate(e.map(fetch,selected),1):
  print(n,i,flush=True)
(p/'genova-selected.json').write_text(json.dumps(selected,indent=2))
