import json
from pathlib import Path
import numpy as np
from adaptbatch.predictor import BaseOutputPredictor,PredictionOutput
from adaptbatch.request import Request
class Semantic(BaseOutputPredictor):
    version='college_distilbert_log_v1'
    def __init__(self,folder):
        super().__init__()
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.token=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,use_safetensors=True).cuda().eval()
        self.offset=np.array(json.loads((folder/'training.json').read_text())['log_residual_offsets'])
    def predict_rich(self,**kw):
        kw['max_output_tokens']=504
        return super().predict_rich(**kw)
    def _predict_uncached(self,*,prompt_text,**kw):
        x=self.token(prompt_text,return_tensors='pt',truncation=True,max_length=192).to('cuda')
        v=self.model(**x).logits.flatten()[0].clamp(0,7).item()
        lo,mid,hi=map(float,np.clip(np.expm1(v+self.offset),1,504))
        return PredictionOutput(mid,lo,mid,hi,mid,(hi-lo)/mid,self.version)

def workload(n,seed):
    import pandas as pd,hashlib
    from transformers import AutoTokenizer
    folder=sorted(p.parent for p in Path('weights').glob('*/training.json'))[-1]
    path=Path('real_multi_dataset_output_length.parquet')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==json.loads((folder/'training.json').read_text())['sha256']
    d=pd.read_parquet(path)
    d=d[(d.split=='test') & (d.prompt_tokens<=512) & (d.response_tokens<=504)].sample(n,random_state=seed)
    tok=AutoTokenizer.from_pretrained('gpt2')
    times=np.random.default_rng(seed).exponential(1/30,n).cumsum()
    requests=[]
    for i,r in enumerate(d.itertuples()):
        ids=tok.encode(r.prompt_text,truncation=True,max_length=512)
        requests.append(Request(i,float(times[i]),len(ids),int(r.response_tokens),task='chat',prompt_ids=ids,prompt_text=r.prompt_text))
    return requests,folder
