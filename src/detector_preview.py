import os, cv2, yaml, time
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def load_cfg(p="config.yaml"):
    with open(p, "r") as f: return yaml.safe_load(f)

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def polygon_mask(shape, poly_pts):
    if not poly_pts: return None
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = np.array(poly_pts, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    return mask

def bbox_area(xyxy):  # [x1,y1,x2,y2]
    w = max(0.0, xyxy[2]-xyxy[0]); h = max(0.0, xyxy[3]-xyxy[1])
    return w*h

def iou(a, b):  # a,b: [x1,y1,x2,y2]
    tl = np.maximum(a[:2], b[:2]); br = np.minimum(a[2:], b[2:])
    wh = np.maximum(0.0, br - tl)
    inter = wh[0]*wh[1]
    ua = (a[2]-a[0])*(a[3]-a[1]); ub = (b[2]-b[0])*(b[3]-b[1])
    return inter / max(1e-6, (ua + ub - inter))

def main():
    cfg = load_cfg()
    vids = cfg["videos"]
    device = "mps" if cfg.get("device","cpu")=="mps" else "cpu"
    imgsz = int(cfg.get("imgsz", 640))
    conf_lo = float(cfg.get("conf_lo", 0.15))
    nms_iou = float(cfg.get("nms_iou", 0.7))
    classes_cfg = cfg.get("classes", None)

    model = YOLO("yolov8n.pt")  # detector base
    # mapeo de nombres->ids proviene del propio modelo
    name2id = {v:k for k,v in model.model.names.items()}
    class_ids = None
    if classes_cfg:
        class_ids = [name2id[c] for c in classes_cfg if c in name2id]

    for v in vids:
        path = v["path"]; name = v["name"]
        out_dir = os.path.join(cfg["output_dir"], name); ensure_dir(out_dir)

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(os.path.join(out_dir,"detector_preview.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))

        # ROI poligonal desde config (si existe)
        roi_poly = v.get("roi", None)
        mask = polygon_mask((H,W,3), roi_poly) if roi_poly else None
        min_area = (W*H) * float(v.get("min_area_ratio", 0.0015))  # ajustable por video
        min_ar, max_ar = 0.7, 5.0

        prev_boxes = []  # para “persistencia”
        persist_hits, total_candidates = 0, 0

        t0 = time.time(); frames = 0
        while True:
            ok, frame = cap.read()
            if not ok: break

            show = frame.copy()
            infer_frame = frame
            if mask is not None:
                # negra fuera de ROI
                infer_frame = frame.copy()
                infer_frame[mask==0] = 0

            res = model.predict(
                source=infer_frame, device=device, imgsz=imgsz,
                conf=conf_lo, iou=nms_iou, verbose=False
            )[0]

            boxes = res.boxes
            xyxy = boxes.xyxy.cpu().numpy().astype(float)
            conf = boxes.conf.cpu().numpy().astype(float)
            cls  = boxes.cls.cpu().numpy().astype(int)

            # filtrar por clase
            if class_ids is not None:
                keep = np.isin(cls, class_ids)
                xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]

            # filtros geométricos
            keep_idx = []
            for i,bb in enumerate(xyxy):
                area = bbox_area(bb)
                w = max(1.0, bb[2]-bb[0]); h = max(1.0, bb[3]-bb[1])
                ar = w/h
                if area < min_area: continue
                if not (min_ar <= ar <= max_ar): continue
                keep_idx.append(i)
            if len(keep_idx):
                xyxy = xyxy[keep_idx]; conf = conf[keep_idx]; cls = cls[keep_idx]
            else:
                xyxy = np.zeros((0,4)); conf = np.zeros((0,)); cls = np.zeros((0,), dtype=int)

            # persistencia simple: cuántas cajas tienen IoU>0.3 con alguna del frame previo
            for bb in xyxy:
                total_candidates += 1
                ok_prev = any(iou(bb, pb) > 0.3 for pb in prev_boxes)
                if ok_prev: persist_hits += 1
            prev_boxes = [bb.copy() for bb in xyxy]

            # overlay
            for bb,sc,ci in zip(xyxy, conf, cls):
                x1,y1,x2,y2 = map(int, bb)
                cv2.rectangle(show, (x1,y1), (x2,y2), (0,255,0), 2)
                label = f"{model.model.names[int(ci)]} {sc:.2f}"
                cv2.putText(show, label, (x1, max(20,y1-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # dibuja ROI si existe
            if mask is not None and roi_poly:
                pts = np.array(roi_poly, dtype=np.int32)
                cv2.polylines(show, [pts], isClosed=True, color=(255,255,0), thickness=2)
                cv2.putText(show, "ROI", tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            # contadores on-screen
            cv2.putText(show, f"Detections: {len(xyxy)}", (15,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
            if len(conf):
                cv2.putText(show, f"Mean conf: {np.mean(conf):.2f}", (15,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)

            writer.write(show)
            frames += 1

        writer.release(); cap.release()
        dt = max(1e-6, time.time()-t0)
        fps_eff = frames/dt
        persistence = (persist_hits / max(1, total_candidates)) * 100.0

        with open(os.path.join(out_dir,"detector_stats.txt"), "w") as f:
            f.write(f"Frames: {frames}\n")
            f.write(f"Effective FPS (end-to-end): {fps_eff:.2f}\n")
            f.write(f"Persistence score (IoU>0.3 vs prev): {persistence:.2f}%\n")
        print(f"[{name}] FPS_eff={fps_eff:.2f} | Persistence={persistence:.2f}% | Preview: {out_dir}/detector_preview.mp4")

if __name__ == "__main__":
    main()
