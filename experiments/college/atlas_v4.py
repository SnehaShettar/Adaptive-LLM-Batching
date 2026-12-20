"""ATLAS V4. Put beside run.cmd. Run .venv\x5cScripts\x5cpython.exe -u atlas_v4.py
Default: warmup, profile, validate, paired experiment. Re-run to resume.
--trial uses separate short outputs. --pack rebuilds the archive without GPU work.
"""
import os,sys,time,json,random,hashlib,traceback,zipfile,csv,statistics,math,argparse
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    os.chdir(ROOT)
    os.environ['HF_HOME']=str(ROOT/'.hf')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['HF_HUB_DISABLE_XET']='1'
import numpy as np
from adaptbatch.engine import run
from adaptbatch.metrics import SLO,summarize
from adaptbatch.kv_cache import BlockManager
from adaptbatch.schedulers import make_scheduler
from adaptbatch.schedulers.harp import HARPBatchScheduler
from adaptbatch.predictor import EMAOutputPredictorV2
from adaptbatch.workload import WorkloadConfig,generate,TaskProfile
from adaptbatch.cost_model import CostModel
MIX={'chat':TaskProfile(.55,120,.7,100,.6),'summarize':TaskProfile(.25,500,.4,50,.5),'code':TaskProfile(.20,200,.5,250,.5)}
def write(p,v):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,allow_nan=False,default=lambda x:x.item()),encoding='utf8')
    tmp.replace(p)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def pack():
    tmp=dest.with_suffix('.partial')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.write(__file__,Path(__file__).name)
        for f in sorted(out.iterdir()):
            if f.suffix in ('.csv','.json','.txt'):z.write(f,out.name+'/'+f.name)
    tmp.replace(dest)
def shape(items):
    # Single-token chunks are grouped with decode, including final partial chunks.
    p=sum(n for n,c in items if n>1)
    d=sum(n==1 for n,c in items)
    return ('mixed' if p and d else 'prefill' if p else 'decode',p,d,max((n+c for n,c in items),default=0),len(items))
def keys(x):
    phase,p,d,ctx,b=x
    base=(phase,int(math.ceil(p/128)),int(math.ceil(d/8)))
    return [base+(int(math.ceil(ctx/256)),int(math.ceil(b/8))),base,(phase,),()]
class Lookup:
    def __init__(self,rows):
        groups=defaultdict(list)
        for x,y in rows:
            for k in keys(x):groups[k].append(y)
        self.table={k:tuple(map(float,np.percentile(v,[10,50,90]))) for k,v in groups.items() if len(v)>=5}
    def get(self,x,flat=False):
        if flat:return self.table[()]
        return next(self.table[k] for k in keys(x) if k in self.table)
class Blind(EMAOutputPredictorV2):
    def predict_rich(self,**kw):
        kw['max_output_tokens']=504
        return super().predict_rich(**kw)
class Empirical(HARPBatchScheduler):
    """Use native HARP candidate scoring with an enumerated grid, no roofline knee."""
    def __init__(self,kv,table,flat):
        super().__init__(kv,predictor=Blind(),ttft_slo=1.,tpot_slo=.05,use_feedback=False)
        self.table=table
        self.flat=flat
    def _predict_batch(self,items):
        if not items:return 0.,0.,0.,0.,0.
        lo,mid,hi=self.table.get(shape(items),self.flat)
        return mid,lo,hi,0.,0.
    def _current_budget(self,now,decodes):
        partial=[r for r in self.running if r.in_prefill]
        if not partial and not self.waiting:
            self.token_budget=max(1,len(decodes))
            return self.token_budget
        self._last_slo_pressure=max([0.]+[(now-r.arrival_time)/self.ttft_slo for r in self.waiting])
        ordered=self._order_waiting(now)
        reserve=self._admission_reserve()
        total=sum(r.pending for r in partial+ordered)
        choices=sorted({min(total,x) for x in (32,64,128,256,512,1024,2048)})
        options=[self._simulate_candidate(now,decodes,ordered,partial,reserve,p) for p in choices]
        valid=[e for e in options if e.feasible]
        best=min(valid,key=lambda e:(e.score,e.budget)) if valid else None
        self.token_budget=best.budget if best else len(decodes)+128
        return self.token_budget
    def on_step_end(self,now,out,step_time,finished):
        self.step_ema+=.1*(step_time-self.step_ema)
        return super().on_step_end(now,out,step_time,finished)
def err(rows,table):
    result={}
    for ph in ['all','prefill','mixed','decode']:
        g=[(x,t) for x,t in rows if ph=='all' or x[0]==ph]
        if not g:continue
        v={'n':len(g)}
        for name,flat in [('constant',True),('lookup',False)]:
            diff=[abs(table.get(x,flat)[1]-y) for x,y in g]
            v[name+'_mae_ms']=1000*statistics.mean(diff)
            v[name+'_mape_pct']=100*statistics.mean(a/y for a,(_,y) in zip(diff,g))
        result[ph]=v
    return result
def trace(seed,rate,cv,n):
    return generate(WorkloadConfig(rate=rate,num_requests=n,seed=seed,burstiness=cv,mix=MIX,max_prompt=512,max_output=504,vocab_size=50257))
def controller(name,kv,table,legacy):
    if name in ('lookup','constant'):return Empirical(kv,table,name=='constant')
    if name=='legacy_harp':return make_scheduler('harp',kv,predictor=Blind(),cost_model=legacy,tpot_slo=.05,ttft_slo=1.)
    if name.startswith('profile'):return make_scheduler('chunked',kv,token_budget=int(name[7:]))
    return make_scheduler(name,kv)
def main(trial):
    import torch
    from adaptbatch.gpu.executor import TorchExecutor
    from adaptbatch.gpu.model import load_hf_gpt2
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. No CPU substitution.')
    torch.manual_seed(42)
    old=ROOT/'runs/20261218T165820_640103Z_full/cost.json'
    legacy=CostModel.from_json(str(old)) if old.exists() else None
    info=dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),cuda=torch.version.cuda,model='gpt2',dtype='float16',trial=trial,legacy=bool(legacy),script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    meta=out/'environment.json'
    if meta.exists() and read(meta)!=info:raise RuntimeError('Different environment. Rename the v4 output folder before starting a separate run.')
    write(meta,info)
    print(info,'Loading cached GPT-2. No model training.',flush=True)
    model=load_hf_gpt2('gpt2','cuda',torch.float16)
    class Meter(TorchExecutor):
        def execute(self,batch):
            x=shape([(it.num_tokens,it.req.num_computed) for it in batch.items])
            dt,tokens=super().execute(batch)
            self.rows.append((x,dt))
            return dt,tokens
    def replay(name,seed,rate,cv,blocks,count,table=None):
        kv=BlockManager(blocks,16)
        sched=controller(name,kv,table,legacy)
        req=trace(seed,rate,cv,count)
        ex=Meter(model,kv,'cuda',torch.float16)
        ex.rows=[]
        torch.cuda.synchronize()
        start=time.perf_counter()
        result=run(sched,req,ex,max_time=300)
        torch.cuda.synchronize()
        wall=time.perf_counter()-start
        row=summarize(result,SLO(1.,.05))
        if row['completed']!=count or result.timed_out:raise RuntimeError('Incomplete replay '+name)
        row.update(policy=name,seed=seed,rate=rate,cv=cv,blocks=blocks,wall_s=wall,wall_tok_s=sum(r.num_generated for r in result.requests)/wall)
        return row,ex.rows
    print('Warming up the GPU...',flush=True)
    replay('chunked',7000,30,1,2048,6)
    n=8 if trial else 60
    plans=[('train',7101,30,1,128),('train',7102,60,1,512),('train',7103,30,2,256),('train',7104,15,1,1024),('test',7201,30,1,512),('test',7202,60,2,256)]
    for split,seed,r,cv,b in plans:
        file=out/f'{split}_{seed}.json'
        if not file.exists():
            print('Profiling',split,seed,'budget',b,flush=True)
            _,rows=replay('profile'+str(b),seed,r,cv,2048,n)
            write(file,rows)
    def collect(tag):return [row for f in sorted(out.glob(tag+'_*.json')) for row in read(f)]
    tr,te=collect('train'),collect('test')
    table=Lookup(tr)
    write(out/'lookup.json',[[k,v] for k,v in table.table.items()])
    report=err(te,table)
    write(out/'heldout.json',report)
    print('Held-out timing errors:',report,flush=True)
    pack()
    policies=['continuous','chunked','constant','lookup']+(['legacy_harp'] if legacy else [])
    cases=[(30,1,2048)] if trial else [(30,1,2048),(60,1,2048),(30,2,2048),(30,1,512)]
    jobs=[]
    for idx,(r,c,b) in enumerate(cases):
        order=policies.copy()
        random.Random(778+idx).shuffle(order)
        for j in range(1 if trial else len(order)):
            seed=7300+10*idx+j
            for policy in order[j:]+order[:j]:jobs.append((policy,seed,r,c,b))
    for i,(name,seed,r,c,b) in enumerate(jobs,1):
        file=out/f'job_{i:03d}.json'
        if file.exists():continue
        print(f'[{i}/{len(jobs)}] {name} seed={seed} rate={r} CV={c} blocks={b}',flush=True)
        row,rows=replay(name,seed,r,c,b,n,table)
        write(file,dict(metrics=row,timing=err(rows,table)))
        print('P99 TTFT ms',round(row['ttft_p99']*1000,3),'tokens/s',round(row['throughput_tok_s'],2),flush=True)
        if i%len(policies)==0:pack()
    metrics=[read(f)['metrics'] for f in sorted(out.glob('job_*.json'))]
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    write(out/'complete.json',dict(comparisons=len(metrics),training_steps=len(tr),test_steps=len(te)))
    print('FINISHED',len(metrics),'comparisons',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trial',action='store_true')
    p.add_argument('--pack',action='store_true')
    args=p.parse_args()
    out=ROOT/('ATLAS_V4_trial' if args.trial else 'ATLAS_V4_results')
    dest=out.with_suffix('.zip')
    out.mkdir(exist_ok=True)
    if not args.pack:
        try:
            (out/'error.txt').unlink(missing_ok=True)
            main(args.trial)
        except BaseException:
            (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            raise
        finally:pack()
    else:pack()
    print('Saved',dest)
