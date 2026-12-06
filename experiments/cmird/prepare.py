"""Create a duplicate-aware CMIRD split and mixed training manifests."""
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
from zipfile import ZipFile
import hashlib
import json
import random
import re
import shutil
import cv2
import numpy as np

root = Path('runs/cmird')
archive = root / 'cmird-v1.zip'
output = root / 'dataset'
previous = json.loads(Path('runs/bharatpothole/training-selection.json').read_text())
def phash_bytes(data):
    im = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
    if im is None:
        raise ValueError('Unreadable image')
    dct = cv2.dct(np.float32(cv2.resize(im, (32,32))))[:8,:8].ravel()[1:]
    value = 0
    for bit in dct > np.median(dct):
        value = value << 1 | int(bit)
    return value

def group(name):
    v = re.match(r'video_(\d+)_', name)
    if v:
        return 'video_' + v.group(1)
    d = re.search(r'\d{4}-\d\d-\d\d', name)
    if d:
        return 'vlcsnap_' + d.group()
    raise ValueError(name)

def near(value, others):
    return any((value ^ other).bit_count() <= 4 for other in others)

# Select test and validation groups using names and counts, before inference.
test_group, val_group = 'video_23', 'video_05'
by_sha = defaultdict(list)
with ZipFile(archive) as z:
    bad = z.testzip()
    assert bad is None, bad
    for path in z.namelist():
        if '/images/' not in path or not path.lower().endswith('.jpg'):
            continue
        labelpath = path.replace('/images/', '/detection-object/labels/').rsplit('.',1)[0] + '.txt'
        data = z.read(path)
        boxes = []
        for line in z.read(labelpath).decode().splitlines():
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError((labelpath, line))
            if fields[0] == '4':
                coords = [float(x) for x in fields[1:]]
                assert all(0 <= x <= 1 for x in coords)
                boxes.append(coords)
        sha = hashlib.sha256(data).hexdigest()
        by_sha[sha].append({'source_path':path, 'label_path':labelpath, 'group':group(PurePosixPath(path).name), 'sha256':sha, 'boxes':boxes, 'phash':phash_bytes(data)})
    ambiguous = []
    records = []
    for sha, copies in sorted(by_sha.items()):
        if len({json.dumps(x['boxes'],sort_keys=True) for x in copies}) > 1 or len({x['group'] for x in copies}) > 1:
            ambiguous.append(sha)
            continue
        records.append(sorted(copies,key=lambda x:x['source_path'])[0])
    prev_hash = [phash_bytes(Path(x).read_bytes()) for x in previous['train']]
    test0 = [r for r in records if r['group'] == test_group]
    test = [r for r in test0 if not near(r['phash'], prev_hash)]
    val0 = [r for r in records if r['group'] == val_group]
    val = [r for r in val0 if not near(r['phash'], [x['phash'] for x in test] + prev_hash)]
    hold = [x['phash'] for x in test+val]
    eligible = [r for r in records if r['group'] not in (test_group,val_group) and not near(r['phash'],hold)]
    # The separate Jodhpur preview is withheld too; exclude close matches.
    cap = cv2.VideoCapture('runs/internet_dashcam_20261004/jodhpur_clear.mp4')
    jodhpur = []
    index = 0
    while True:
        ok, im = cap.read()
        if not ok: break
        if index % 5 == 0:
            ok, encoded = cv2.imencode('.jpg',im)
            assert ok
            jodhpur.append(phash_bytes(encoded.tobytes()))
        index += 1
    cap.release()
    eligible0 = eligible
    eligible = [r for r in eligible if not near(r['phash'],jodhpur)]
    def sample(rows,n,seed):
        rng=random.Random(seed); groups=defaultdict(list)
        for r in rows: groups[r['group']].append(r)
        for items in groups.values(): rng.shuffle(items)
        keys=sorted(groups);rng.shuffle(keys);result=[]
        while len(result)<n and keys:
            remaining=[]
            for key in keys:
                if groups[key] and len(result)<n: result.append(groups[key].pop())
                if groups[key]: remaining.append(key)
            keys=remaining
        return result
    pos=sample([r for r in eligible if r['boxes']],400,101)
    neg=sample([r for r in eligible if not r['boxes']],400,102)
    selected={'train':pos+neg,'val':val,'test':test}
    out=[]
    for split, subset in selected.items():
        (output/'images'/split).mkdir(parents=True,exist_ok=True)
        (output/'labels'/split).mkdir(parents=True,exist_ok=True)
        for r in subset:
            name = r['sha256'][:16]+'.jpg'
            (output/'images'/split/name).write_bytes(z.read(r['source_path']))
            (output/'labels'/split/(name[:-4]+'.txt')).write_text(''.join('0 '+' '.join(str(x) for x in box)+'\n' for box in r['boxes']))
            out.append({k:v for k,v in r.items() if k!='phash'}|{'file':name,'split':split})
    summary={k:{'images':len(v),'positives':sum(bool(x['boxes']) for x in v),'boxes':sum(len(x['boxes']) for x in v),'groups':dict(Counter(x['group'] for x in v))} for k,v in selected.items()}
    digest=hashlib.sha256()
    with archive.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    info={'archive_sha256':digest.hexdigest(),'source':'https://www.kaggle.com/datasets/ammanaveen/custom-multitask-indian-road-dataset-cmird','raw_images':sum(map(len,by_sha.values())),'unique_sha':len(by_sha),'ambiguous_duplicate_groups_excluded':len(ambiguous),'test_group':test_group,'validation_group':val_group,'test_near_previous_training_excluded':len(test0)-len(test),'validation_near_test_or_previous_training_excluded':len(val0)-len(val),'train_near_holdouts_excluded':len(records)-len(test0)-len(val0)-len(eligible0),'train_near_jodhpur_excluded':len(eligible0)-len(eligible),'summary':summary,'records':out}
    (root/'manifest.json').write_text(json.dumps(info,indent=2))
    print(json.dumps({k:v for k,v in info.items() if k!='records'},indent=2),flush=True)
