import ast,collections,copy,hashlib,json,math,statistics,time,typing
from pathlib import Path
import numpy as np
def compatible(a, b):
    return abs(a['pos1'] - b['pos1']) <= 100 and min(a['qgap'], b['qgap']) / max(a['qgap'], b['qgap']) >= 0.7

def components(events):
    p = list(range(len(events)))

    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i
    for i, a in enumerate(events):
        for j, b in enumerate(events[:i]):
            if compatible(a, b):
                p[find(i)] = find(j)
    out = collections.defaultdict(list)
    for i, e in enumerate(events):
        out[find(i)].append(e)
    assert sum(map(len, out.values())) == len(events)
    return list(out.values())
