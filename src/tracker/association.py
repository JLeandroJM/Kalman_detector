# src/tracker/association.py
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_xyxy(a, b):
    # a: Nx4, b: Mx4
    tl = np.maximum(a[:,None,:2], b[None,:,:2])
    br = np.minimum(a[:,None,2:], b[None,:,2:])
    wh = np.clip(br - tl, 0, None)
    inter = wh[:,:,0]*wh[:,:,1]
    area_a = (a[:,2]-a[:,0])*(a[:,3]-a[:,1])
    area_b = (b[:,2]-b[:,0])*(b[:,3]-b[:,1])
    union = area_a[:,None] + area_b[None,:] - inter
    return inter / np.clip(union, 1e-6, None)

def mahala_cost(pred_meas, meas, S_inv):
    # distancia de Mahalanobis^2, devolvemos matriz NxM
    diff = pred_meas[:,None,:] - meas[None,:,:]
    # (x^T S^-1 x)
    return np.einsum('nmd,dd,nmd->nm', diff, S_inv, diff)

def hungarian(cost, cost_thresh=np.inf):
    r, c = linear_sum_assignment(cost)
    matches = [(ri, ci) for ri,ci in zip(r,c) if cost[ri,ci] <= cost_thresh]
    unmatched_rows = [i for i in range(cost.shape[0]) if i not in r]
    unmatched_cols = [j for j in range(cost.shape[1]) if j not in c]
    return matches, unmatched_rows, unmatched_cols
