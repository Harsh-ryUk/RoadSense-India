import torch,cv2
from ultralytics import YOLO
torch.set_num_threads(2); cv2.setNumThreads(1)
model=YOLO('runs/kent-potholes/training/weights/best.pt')
model.train(data='runs/rdd2022-india/dataset/dataset.yaml',epochs=8,imgsz=416,batch=8,device='cpu',workers=0,seed=42,project='runs/rdd2022-india',name='training',exist_ok=False,plots=False,verbose=False)
