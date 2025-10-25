# src/detector.py
from ultralytics import YOLO
import torch
import numpy as np

class YoloDetector:
    def __init__(self, model_name="yolov8n.pt", device="mps", imgsz=640, conf_hi=0.5, conf_lo=0.15, iou_th=0.7, classes=None):
        self.model = YOLO(model_name)
        self.device = device if torch.backends.mps.is_available() and device == "mps" else "cpu"
        self.imgsz = imgsz
        self.conf_hi, self.conf_lo = conf_hi, conf_lo
        self.iou_th = iou_th
        # map classes to YOLO indices
        self.class_names = self.model.model.names
        if classes:
            wanted = set(classes)
            self.class_ids = [i for i,nm in self.class_names.items() if nm in wanted]
        else:
            self.class_ids = None  # all

    def infer(self, frame_bgr):
        # Ultralytics acepta numpy BGR; devuelve boxes por imagen
        res = self.model.predict(source=frame_bgr, device=self.device, imgsz=self.imgsz, conf=self.conf_lo, iou=self.iou_th, verbose=False)[0]
        # boxes.xyxy, boxes.conf, boxes.cls
        boxes = res.boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(float)
        conf = boxes.conf.cpu().numpy().astype(float)
        cls  = boxes.cls.cpu().numpy().astype(int)
        if self.class_ids is not None:
            keep = np.isin(cls, self.class_ids)
            xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
        # separa high/low conf para asociación 2 etapas
        hi_mask = conf >= self.conf_hi
        return (
            np.concatenate([xyxy[hi_mask], conf[hi_mask,None], cls[hi_mask,None]], axis=1),  # dets_hi: [x1,y1,x2,y2,conf,cls]
            np.concatenate([xyxy[~hi_mask], conf[~hi_mask,None], cls[~hi_mask,None]], axis=1) # dets_lo
        )
