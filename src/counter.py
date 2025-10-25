# src/utils/geometry.py
import numpy as np

def seg_intersects(p, q, a, b):
    # p->q (track step), a->b (tripwire)
    def cross(u,v): return u[0]*v[1]-u[1]*v[0]
    p, q, a, b = map(np.asarray, (p,q,a,b))
    r, s = q-p, b-a
    denom = cross(r, s)
    if abs(denom) < 1e-9: return False
    t = cross(a-p, s) / denom
    u = cross(a-p, r) / denom
    return 0<=t<=1 and 0<=u<=1
