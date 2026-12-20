import argparse, csv, json, random, sys, time, traceback, zipfile, subprocess, platform, copy, os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from adaptbatch.cost_model import ResidualLatencyModel
from adaptbatch.schedulers import make_scheduler
from adaptbatch.predictor import EMAOutputPredictorV2
from adaptbatch.engine import run
from adaptbatch.kv_cache import BlockManager
from adaptbatch.metrics import SLO,summarize
from adaptbatch.workload import WorkloadConfig,generate

SHA='2c7fefe4c9714731b9b7d0c02d6e5d2bd479eba6'
class BlindEMA(EMAOutputPredictorV2):
    def predict_rich(self,**kw):
        kw['max_output_tokens']=504
        return super().predict_rich(**kw)

def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2,default=str),encoding='utf8')
def append(name,row):
    p=out/name
    with p.open('a',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        if f.tell()==0:w.writeheader()
        w.writerow(row)
def package():
    tmp=Path('building.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        for p in Path('runs').rglob('*'):
            if p.is_file():z.write(p)
        for p in Path('.').glob('*.py'):z.write(p)
    tmp.replace('ATLAS_results.zip')

def policy(name,kv,cost,learned=None):
    kw={}
    if name in ('adaptive','harp','harp_ridge'):
        kw.update(cost_model=cost,ttft_slo=1.,tpot_slo=.05)
    if name.startswith('harp'):
        kw.update(predictor=BlindEMA(),residual_model=copy.deepcopy(learned) if name=='harp_ridge' else None)
    if name in ('static','dynamic'):kw['max_new_tokens']=512
    return make_scheduler(name.split('_')[0],kv,**kw)

def fit(cost,train,test):
    model=ResidualLatencyModel.fit_linear_residual(cost,[x[0] for x in train],[x[1] for x in train],[x[2] for x in train])
    if not model.is_learned or not test: raise ValueError('Insufficient latency measurements')
    model.save_safe(str(out/'ridge'))
    y=np.array([x[1] for x in test])
    stats=dict(train_steps=len(train),test_steps=len(test))
    for k,p in [('roofline',[cost.step_time(x[0]) for x in test]),('ridge',[model.predict_step(x[0],x[2])[0] for x in test])]:
        stats[k+'_mape_pct']=float(100*np.mean(np.abs(y-p)/y))
    print(stats)
    save('latency_metrics.json',stats)
    return model

def execute(args):
    import torch, transformers
    from adaptbatch.gpu.model import load_hf_gpt2,random_model,tiny_config
    from adaptbatch.gpu.profile import profile
    from adaptbatch.gpu.executor import TorchExecutor
    from adaptbatch.gpu.run_real import GPT2_MIX
    info=dict(commit=SHA,python=sys.version,os=platform.system(),torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,args=vars(args))
    save('environment.json',info)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Check nvidia-smi and PyTorch wheel. No CPU fallback.')
    torch.manual_seed(42)
    x=torch.ones(128,128,device='cuda',dtype=torch.float16)
    assert (x@x)[0,0].item()==128
    info.update(gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),free_total_bytes=torch.cuda.mem_get_info())
    print(info)
    save('environment.json',info)
    if args.mode=='check':return
    if args.mode=='train':
        from train import train
        return train(args,out)
    if args.mode=='qwen':
        from qwen import bench
        return bench(args,out,append)
    smoke=args.mode=='smoke'
    mdl=random_model(tiny_config(),'cuda',torch.float16) if smoke else load_hf_gpt2('gpt2','cuda',torch.float16)
    with torch.inference_mode():
        cost,raw=profile(mdl,'cuda',torch.float16,reps=2 if smoke else 5)
        cost.to_json(str(out/'cost.json'))
        save('profile.json',raw)
        def trace(seed,rate,cv,n):
            return generate(WorkloadConfig(rate=rate,num_requests=n,seed=seed,burstiness=cv,mix=GPT2_MIX,max_prompt=48 if smoke else 512,max_output=12 if smoke else 504,vocab_size=mdl.cfg.vocab_size))
        def collect(seed,split):
            kv=BlockManager(2048,16)
            rows=[]
            class Recorder(TorchExecutor):
                def execute(self,batch):
                    items=[(i.num_tokens,i.req.num_computed) for i in batch.items]
                    dt,tokens=super().execute(batch)
                    rows.append((items,dt,kv.utilization))
                    return dt,tokens
            res=run(policy('chunked',kv,cost),trace(seed,20,1,24),Recorder(mdl,kv,'cuda',torch.float16),max_time=300)
            if summarize(res)['completed']!=24:raise RuntimeError('incomplete calibration')
            with (out/(split+'.jsonl')).open('w') as f:
                for items,dt,u in rows:f.write(json.dumps(dict(seed=seed,items=items,measured_step_s=dt,kv_util=u))+'\n')
            return rows
        learned=None
        if args.mode in ('full','fit'):
            print('Fitting latency correction on separate CUDA traces')
            learned=fit(cost,collect(901,'train'),collect(902,'test'))
            package()
            if args.mode=='fit':return
        cases=[(30,1,2048)]
        if args.mode=='full':cases+=[(5,1,2048),(15,1,2048),(60,1,2048),(30,2,2048),(30,1,512)]
        names=['continuous','chunked','adaptive','harp']
        if args.mode=='semantic':
            from semantic import Semantic,workload
            names=['adaptive','harp','harp_distilbert']
        if learned:names+=['harp_ridge']
        if args.baselines and not smoke:names+=['static','dynamic']
        for seed in range(args.seeds):
            for rate,cv,blocks in cases:
                requests=trace(seed,rate,cv,6 if smoke else args.requests)
                if args.mode=='semantic':
                    requests,folder=workload(args.requests,seed)
                    save('checkpoint.json',{'directory':folder.name})
                order=names.copy()
                random.Random(seed+blocks+rate+cv).shuffle(order)
                for name in order:
                    print('Running',name,rate,cv,blocks,seed,flush=True)
                    kv=BlockManager(blocks,16)
                    torch.cuda.reset_peak_memory_stats()
                    scheduler=policy(name,kv,cost,learned)
                    if name=='harp_distilbert':
                        scheduler.predictor=Semantic(folder)
                        scheduler.predictor.predict_rich(prompt_text='warmup prompt',prompt_len=2,task='chat')
                        scheduler.predictor.total_overhead_ms=0.
                        scheduler.predictor.total_predictions=0
                    start=time.perf_counter()
                    result=run(scheduler,copy.deepcopy(requests),TorchExecutor(mdl,kv,'cuda',torch.float16),max_time=300)
                    row=summarize(result,SLO(1.,.05))
                    row.update(scheduler=name,hardware=info['gpu'],model='tiny-random' if smoke else 'gpt2',rate=rate,burstiness=cv,blocks=blocks,seed=seed,execution_mode='measured_trace_replay',wall_s=time.perf_counter()-start,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,valid=int(row['completed']==len(requests) and not result.timed_out))
                    row.update(workload='held_out_text' if args.mode=='semantic' else 'synthetic',predictor_ms=getattr(getattr(scheduler,'predictor',None),'mean_overhead_ms',''))
                    del scheduler
                    append('comparison.csv',row)
                    print('completed',row['completed'],'TTFT p99 s',row['ttft_p99'],'tok/s',row['throughput_tok_s'])
                    for r in result.requests:
                        append('requests.csv',dict(policy=name,seed=seed,rate=rate,cv=cv,blocks=blocks,id=r.req_id,prompt=r.prompt_len,target=r.output_len,finish=r.finish_time,ttft=r.ttft if r.finish_time is not None else '',tpot=r.tpot if r.finish_time is not None else ''))
                package()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['check','smoke','quick','full','fit','qwen','train','semantic','pack'])
    p.add_argument('--seeds',type=int,default=1,choices=range(1,11))
    p.add_argument('--requests',type=int,default=60)
    p.add_argument('--baselines',action='store_true')
    p.add_argument('--size',choices=['0.5','1.5','3'],default='0.5')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch',type=int,default=8)
    args=p.parse_args()
    if args.mode=='pack':package();sys.exit()
    out=Path('runs')/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+args.mode)
    out.mkdir(parents=True)
    try:
        if min(args.requests,args.epochs,args.batch)<1:raise ValueError('Positive counts required')
        execute(args)
        save('status.json',{'status':'finished'})
    except BaseException:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise
    finally:
        package()
        print('Results saved to ATLAS_results.zip')
