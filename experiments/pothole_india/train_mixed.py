from pathlib import Path
import torch,cv2
from ultralytics import YOLO
root=Path('runs/rdd2022-india/mixed');root.mkdir(parents=True,exist_ok=True)
india=Path('runs/rdd2022-india/dataset');kent=Path('runs/kent-potholes/dataset')
for split in ['train','val']:
 images=sorted((india/'images'/split).glob('*.jpg'))+sorted((kent/'images'/split).glob('*.jpg'))
 (root/f'{split}.txt').write_text(''.join(str(p.resolve())+'\n' for p in images));print(split,len(images),flush=True)
(root/'data.yaml').write_text(f'path: "{root.resolve()}"\ntrain: train.txt\nval: val.txt\nnames:\n  0: pothole\n')
torch.set_num_threads(2);cv2.setNumThreads(1)
m=YOLO('runs/kent-potholes/training/weights/best.pt');m.train(data=str(root/'data.yaml'),epochs=6,imgsz=416,batch=8,device='cpu',workers=0,seed=42,project=str(root.resolve()),name='training',exist_ok=False,plots=False,verbose=False,optimizer='AdamW',lr0=0.0002,lrf=0.1)
