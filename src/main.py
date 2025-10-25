# src/main.py
import os, cv2, yaml, numpy as np
from pathlib import Path
from tqdm import tqdm
from detector import YoloDetector
from tracker.kalman import create_kf, xyxy_to_cxcywh, cxcywh_to_xyxy
from tracker.association import iou_xyxy
from counter import TripwireCounter
# from tracker.manager import TrackManager   # (implementación que usa kf.predict(), kf.update())

def load_cfg(p="config.yaml"):
    with open(p, "r") as f:
        return yaml.safe_load(f)

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def main():
    cfg = load_cfg()
    det = YoloDetector(device=cfg["device"], imgsz=cfg["imgsz"], 
                       conf_hi=cfg["conf_hi"], conf_lo=cfg["conf_lo"], 
                       iou_th=cfg["nms_iou"], classes=cfg["classes"])

    for v in cfg["videos"]:
        name, path = v["name"], v["path"]
        out_dir = os.path.join(cfg["output_dir"], name); ensure_dir(out_dir)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(os.path.join(out_dir,"annot.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (W,H))
        counter = TripwireCounter(v["lines"])
        # manager = TrackManager(cfg["tracker"], fps=fps)

        K = cfg["det_every_k"]
        t = 0
        pbar = tqdm(total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None, desc=f"Processing {name}")
        while True:
            ok, frame = cap.read()
            if not ok: break
            run_det = (t % K == 0)
            if run_det:
                dets_hi, dets_lo = det.infer(frame)  # [x1,y1,x2,y2,conf,cls]
            # preds = manager.predict_all(dt=1.0/fps)
            # matches1 = manager.associate_and_update(dets_hi, stage=1)
            # matches2 = manager.associate_and_update(dets_lo, stage=2)
            # manager.manage_lifecycle()

            # === MOCK VISUAL (hasta que implementes manager) ===
            # Dibuja solo detecciones hi para verificar pipeline
            if run_det:
                for x1,y1,x2,y2,cf,cl in dets_hi:
                    cv2.rectangle(frame,(int(x1),int(y1)),(int(x2),int(y2)),(0,255,0),2)
            # Dibuja líneas
            for L in v["lines"]:
                p1, p2 = tuple(L["p1"]), tuple(L["p2"])
                cv2.line(frame, p1, p2, (255,255,0), 2)
                cv2.putText(frame, L["name"], p1, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            # # Conteo real (cuando ya tengas manager):
            # for trk in manager.confirmed_tracks():
            #     prev, curr = trk.prev_center, trk.curr_center
            #     crossed = counter.update_track(trk.id, prev, curr)
            #     # draw track, id, etc.

            # Visualizar totales
            y0 = 30
            for k, val in counter.totals.items():
                cv2.putText(frame, f"{k}: {val}", (15,y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,255), 2)
                y0 += 24

            writer.write(frame)
            t += 1; pbar.update(1)

        pbar.close()
        writer.release(); cap.release()
        # Guardar CSV/JSON con counts si quieres
        # ...

if __name__ == "__main__":
    main()
