"""Diagnostic only (not part of the system): where does YOLOv8n miss people on Mall?
200 frames (every 10th). Compares GT head positions with YOLO person boxes by image band."""
import sys, json, numpy as np, cv2
from scipy.io import loadmat
from ultralytics import YOLO
root=sys.argv[1]; out=sys.argv[2]
gt=loadmat(f"{root}/mall_gt.mat"); locs=[gt['frame'][0][i]['loc'][0][0] for i in range(2000)]
model=YOLO("models/yolov8n.pt")
idx=list(range(0,2000,10))
bands=[(0,160),(160,320),(320,480)]
res={}
for name,kw in {"default (imgsz 640, conf 0.35)":dict(imgsz=640,conf=0.35),
                "imgsz 1280, conf 0.35":dict(imgsz=1280,conf=0.35),
                "imgsz 640, conf 0.20":dict(imgsz=640,conf=0.20)}.items():
    gt_b=np.zeros(3); det_b=np.zeros(3); errs=[]
    for i in idx:
        im=cv2.imread(f"{root}/frames/seq_{i+1:06d}.jpg")
        r=model.predict(im,classes=[0],verbose=False,**kw)[0]
        b=r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0,4))
        # head ~ top of the box: use y1 + 0.1*h as the comparable point
        hy=b[:,1]+0.1*(b[:,3]-b[:,1]) if len(b) else np.array([])
        L=locs[i]
        for k,(lo,hi) in enumerate(bands):
            gt_b[k]+=((L[:,1]>=lo)&(L[:,1]<hi)).sum(); det_b[k]+=((hy>=lo)&(hy<hi)).sum()
        errs.append(len(b)-len(L))
    errs=np.array(errs)
    res[name]={"frames":len(idx),"MAE":float(np.abs(errs).mean()),"bias":float(errs.mean()),
               "recall_by_band(top,middle,bottom)":[round(float(d/g),3) for d,g in zip(det_b,gt_b)],
               "gt_heads_by_band":[int(x) for x in gt_b]}
    print(name, res[name], flush=True)
json.dump(res,open(out,"w"),indent=2)
