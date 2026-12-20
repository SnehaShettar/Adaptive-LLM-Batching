"""Run from the Windows kit directory. Independent diagnostics, no automatic changes."""
import json,random,sys,statistics,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import torch
from adaptbatch.gpu.model import load_hf_gpt2
from adaptbatch.gpu.executor import TorchExecutor
from adaptbatch.kv_cache import BlockManager
from adaptbatch.request import Request
from adaptbatch.schedulers.base import ScheduledItem,SchedulerOutput
def measure():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    model=load_hf_gpt2('gpt2','cuda',torch.float16)
    kv=BlockManager(128,16)
    ex=TorchExecutor(model,kv,'cuda',torch.float16)
    rng=np.random.default_rng(42)
    def step(n):
        r=Request(0,0.,prompt_len=n,output_len=1,prompt_ids=rng.integers(0,model.cfg.vocab_size,n).tolist())
        kv.grow(0,n)
        try:return ex.execute(SchedulerOutput([ScheduledItem(r,n)]))[0]
        finally:kv.free(0)
    sizes=[32,64,128,256,384,512,768,1000]
    for n in sizes*3:step(n)
    samples={n:[] for n in sizes}
    slopes=[]
    for _ in range(31):
        order=rng.permutation(sizes)
        for n in order:samples[int(n)].append(step(int(n)))
        slopes.append(float(np.polyfit(sizes,[samples[n][-1] for n in sizes],1)[0]))
    pct=np.percentile(slopes,[25,50,75]).tolist()
    result=dict(gpu=torch.cuda.get_device_name(),model='gpt2',dtype='fp16',seconds=samples,slope_quartiles=pct,positive_central_range=pct[0]>0)
    path=Path('runs')/(str(time.time_ns())+'_recheck')
    path.mkdir(parents=True)
    (path/'prefill_recheck.json').write_text(json.dumps(result,indent=2))
    print(path,pct,'seconds/token. Diagnostic only. No model changes.')
if __name__=='__main__':
    with torch.inference_mode():measure()
