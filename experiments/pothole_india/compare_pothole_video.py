from pathlib import Path
import cv2,torch,json,numpy as np,hashlib
from ultralytics import YOLO
root=Path('runs/rdd2022-india');src=Path('runs/rdd2022-india/genova-pothole-sample.mp4'); weights=[Path('runs/kent-potholes/training/weights/best.pt'),root/'mixed/training/weights/best.pt'];torch.set_num_threads(2);cv2.setNumThreads(1);models=[YOLO(str(w)) for w in weights]
c=cv2.VideoCapture(str(src)); fps=c.get(cv2.CAP_PROP_FPS); frames=int(c.get(cv2.CAP_PROP_FRAME_COUNT)); out=cv2.VideoWriter(str(root/'dashcam-pothole-before-after.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps/6,(1920,580)); assert out.isOpened();rows=[]
for idx in range(frames):
 ok,frame=c.read()
 if not ok: break
 if idx%6:continue
 frame=cv2.resize(frame,(960,540));tiles=[];entry={'frame':idx,'seconds':idx/fps}
 for m,label in zip(models,['before','after']):
  p=m.predict(frame,imgsz=640,conf=.25,iou=.7,device='cpu',verbose=False)[0];pic=frame.copy(); preds=[]
  for b,s in zip(p.boxes.xyxy.cpu().numpy(),p.boxes.conf.cpu().numpy()):
   b=[int(x) for x in b];preds.append({'box':b,'confidence':float(s)});cv2.rectangle(pic,tuple(b[:2]),tuple(b[2:]),(0,165,255),2);cv2.putText(pic,f'{s:.2f}',(b[0],max(b[1]-5,18)),0,.6,(0,165,255),2)
  tile=np.zeros((580,960,3),np.uint8);tile[40:]=pic;cv2.putText(tile,f'{label.upper()} | candidate boxes | {idx/fps:.1f}s',(10,27),0,.7,(255,255,255),2);tiles.append(tile);entry[label]=preds
 sheet=np.hstack(tiles);out.write(sheet);rows.append(entry)
 if idx%150==0:print(idx,flush=True)
 if bool(entry['after']) and not bool(entry['before']):cv2.imwrite(str(root/f'dashcam-pothole-example-{idx:04d}.jpg'),sheet)
c.release();out.release();(root/'video-pothole-comparison.json').write_text(json.dumps({'source':str(src),'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'fps_original':fps,'sample_every_frames':6,'ground_truth':'none','weights_sha256':[hashlib.sha256(w.read_bytes()).hexdigest() for w in weights],'rows':rows},indent=2));print('sampled',len(rows),'counts',*[sum(bool(r[n]) for r in rows) for n in ('before','after')],flush=True)
