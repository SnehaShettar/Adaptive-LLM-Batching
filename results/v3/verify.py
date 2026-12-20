from pathlib import Path
import json,sys,zipfile,hashlib,struct,itertools
import numpy as np,pandas as pd
from scipy.stats import spearmanr
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]))
from adaptbatch.cost_model import CostModel,ResidualLatencyModel
def read(p):return json.loads(p.read_text())
def folder(tag):
    f,=(root/'runs').glob('*_'+tag)
    return f
def check():
    for r in (root/'runs').iterdir():
        assert read(r/'status.json')['status']=='finished'
    full=folder('full')
    d=pd.read_csv(full/'comparison.csv')
    keys=['rate','burstiness','blocks','seed','scheduler']
    cases=[(i,1,2048) for i in (5,15,30,60)]+[(30,2,2048),(30,1,512)]
    expected={(*c,s,p) for c,s,p in itertools.product(cases,range(3),'adaptive chunked continuous static dynamic harp harp_ridge'.split())}
    assert len(d)==126 and set(d[keys].itertuples(index=False,name=None))==expected
    assert ((d.completed==60)&(d.valid==1)&(d.timed_out==0)).all()
    req=pd.read_csv(full/'requests.csv').rename(columns=dict(cv='burstiness',policy='scheduler'))
    assert len(req)==7560 and not req.isna().any().any()
    assert req.groupby(keys+['id']).size().eq(1).all()
    assert req.groupby(keys[:-1]+['id'])[['prompt','target']].nunique().eq(1).all().all()
    for k,g in req.groupby(keys):
        ref=d.set_index(keys).loc[k]
        assert len(g)==60 and np.isclose(g.ttft.quantile(.99),ref.ttft_p99) and np.isclose(g.tpot.quantile(.99),ref.tpot_p99)
        assert np.isclose(((g.ttft<=1)&(g.tpot<=.05)).mean(),ref.slo_attainment)
    q=pd.concat([pd.read_csv(p) for p in (root/'runs').glob('*qwen/qwen.csv')])
    assert q.model.nunique()==3 and len(q)==36 and q.groupby(['model','batch']).size().eq(3).all() and np.allclose(q.output_tok_s,q.batch*64/q.seconds)
    tr=folder('train')
    t=read(tr/'training.json')
    p=pd.read_csv(tr/'predictions.csv')
    assert len(p)==3995 and (p.q10<=p.q50).all() and (p.q50<=p.q90).all()
    e=p.actual-p.q50
    for k,x in zip(['test_mae','test_rmse','test_spearman','coverage_80'],[e.abs().mean(),np.sqrt((e**2).mean()),spearmanr(p.actual,p.q50).statistic,p.actual.between(p.q10,p.q90).mean()]):assert np.isclose(x,t[k])
    cost=CostModel.from_json(str(full/'cost.json'))
    m=ResidualLatencyModel.load_safe(str(full/'ridge'),cost,'replay')
    a=read(full/'latency_metrics.json')
    records=[json.loads(l) for l in (full/'test.jsonl').read_text().splitlines()]
    assert len(records)==566
    for k,fn in [('roofline',lambda x:cost.step_time(x['items'])),('ridge',lambda x:m.predict_step(x['items'],x['kv_util'])[0])]:
        err=100*np.mean([abs(fn(x)/x['measured_step_s']-1) for x in records])
        assert np.isclose(err,a[k+'_mape_pct'])
    for name in ['full','semantic']:
        slope=np.polyfit(*zip(*read(folder(name)/'profile.json')['prefill']),1)[0]
        print(name,'prefill slope s/token',slope,'EXCLUDE calibration' if slope<=0 else 'inspect')
    print('Verified 126 runs, 7560 request records, 36 Qwen trials, 3995 predictions and latency MAPE')
    if len(sys.argv)>1:
        with zipfile.ZipFile(sys.argv[1]) as z:
            assert z.testzip() is None
            files={k.replace(chr(92),'/').split('/')[-1]:k for k in z.namelist()}
            assert json.loads(z.read(files['training.json']))==t
            f=z.read(files['model.safetensors'])
            n=struct.unpack('<Q',f[:8])[0]
            h=json.loads(f[8:8+n]);h.pop('__metadata__',None)
            end=0
            for item in sorted(h.values(),key=lambda x:x['data_offsets'][0]):
                start,stop=item['data_offsets']
                assert start==end and item['dtype']=='F32' and stop-start==4*np.prod(item['shape'])
                end=stop
            assert end==len(f)-8-n
            print(len(h), 'tensors',end//4,'parameters',hashlib.sha256(f).hexdigest())
if __name__=='__main__':check()
