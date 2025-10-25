# src/counter.py
from collections import defaultdict
import numpy as np
from .utils.geometry import seg_intersects

class TripwireCounter:
    def __init__(self, lines):
        # lines: [{name, p1:[x,y], p2:[x,y], dir:"forward"/"backward"}]
        self.lines = lines
        self.counted = set()
        self.totals = defaultdict(int)  # por nombre de línea

    def update_track(self, track_id, prev_center, curr_center, dir_vec=None):
        # dir_vec opcional para validar dirección
        crossed_any = False
        for L in self.lines:
            a = np.array(L['p1'], float)
            b = np.array(L['p2'], float)
            if seg_intersects(prev_center, curr_center, a, b):
                key = (track_id, L['name'])
                if key in self.counted: 
                    continue
                # (opcional) validación por dirección usando producto punto
                self.counted.add(key)
                self.totals[L['name']] += 1
                crossed_any = True
        return crossed_any
