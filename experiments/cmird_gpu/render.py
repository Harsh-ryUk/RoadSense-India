"""Render an ordered frame comparison without claiming original playback."""
from pathlib import Path
import json
import cv2
import numpy as np
root=Path('runs/cmird-gpu');source=Path('runs/cmird')
report=json.loads((root/'evaluation.json').read_text());rows=report['rows']
manifest={x['file']:x for x in json.loads((source/'manifest.json').read_text())['records'] if x['split']=='test'}
rows.sort(key=lambda r:manifest[r['image']]['source_path'])
out=cv2.VideoWriter(str(root/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),4,(1280,440));assert out.isOpened()
for row in rows:
    im=cv2.imread(str(source/'dataset/images/test'/row['image']));tiles=[]
    for i in (0,1):
        frame=im.copy()
        for b in row['gt']:cv2.rectangle(frame,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,255,0),3)
        for p in row['predictions'][i]:
            if p['confidence']>=.1:
                b=p['box'];cv2.rectangle(frame,tuple(map(int,b[:2])),tuple(map(int,b[2:])),(0,165,255),3)
                cv2.putText(frame,f'{p["confidence"]:.2f}',(int(b[0]),max(24,int(b[1])-5)),0,.8,(0,165,255),2)
        frame=cv2.resize(frame,(640,360));panel=np.zeros((440,640,3),np.uint8);panel[80:]=frame
        cv2.putText(panel,('BEFORE' if i==0 else 'AFTER')+' | green: dataset label | orange: detector',(8,25),0,.45,(255,255,255),1)
        cv2.putText(panel,'Sampled frames; artificial 4 fps; confidence 0.10',(8,48),0,.42,(0,220,255),1)
        cv2.putText(panel,manifest[row['image']]['source_path'].split('/')[-1],(8,68),0,.4,(210,210,210),1)
        tiles.append(panel)
    out.write(np.hstack(tiles))
out.release();print('rendered frames',len(rows))
