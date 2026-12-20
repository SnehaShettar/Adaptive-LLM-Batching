"""Reproduce the retrospective latency test without loading GPU weights."""
from pathlib import Path
import json
import numpy as np
from experiments.college.atlas_v4 import Lookup,shape,err
ROOT=Path(__file__).resolve().parents[2]/'results/v3'
def calculate():
    full,=(ROOT/'runs').glob('*_full')
    def rows(n):
        raw=map(json.loads,(full/(n+'.jsonl')).read_text().splitlines())
        return [(shape(z['items']),z['measured_step_s']) for z in raw]
    timing=json.loads((ROOT/'prefill_recheck.json').read_text())['seconds']
    slopes=np.polyfit(list(map(int,timing)),list(timing.values()),1)[0]
    return dict(negative=int((slopes<0).sum()),rounds=len(slopes),
                timings_ms={k:float(np.median(timing[k])*1000) for k in timing},
                errors=err(rows('test'),Lookup(rows('train'))))
if __name__=='__main__':print(json.dumps(calculate(),indent=2))
