# src/tracker/kalman.py
import numpy as np
from filterpy.kalman import KalmanFilter

def create_kf(dt=1.0, q_pos=1e-2, q_size=1e-3, r_base=1.0):
    # estado: [cx, cy, w, h, vx, vy, vw, vh]
    kf = KalmanFilter(dim_x=8, dim_z=4)
    kf.F = np.eye(8)
    for i in range(4):
        kf.F[i, i+4] = dt
    kf.H = np.zeros((4,8))
    kf.H[0,0] = kf.H[1,1] = kf.H[2,2] = kf.H[3,3] = 1.0
    kf.P *= 10.0
    q = np.diag([q_pos, q_pos, q_size, q_size, q_pos, q_pos, q_size, q_size])
    kf.Q = q
    kf.R = np.eye(4) * r_base
    return kf

def xyxy_to_cxcywh(x1,y1,x2,y2):
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w/2.0, y1 + h/2.0
    return cx, cy, w, h

def cxcywh_to_xyxy(cx,cy,w,h):
    x1, y1 = cx - w/2.0, cy - h/2.0
    x2, y2 = cx + w/2.0, cy + h/2.0
    return x1, y1, x2, y2
