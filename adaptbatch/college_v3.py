"""Explicit, offline use of the college DistilBERT checkpoint. No registry writes."""
from pathlib import Path
import hashlib,json
import numpy as np
from .predictor import BaseOutputPredictor,PredictionOutput
from .schedulers import make_scheduler

class CollegePredictor(BaseOutputPredictor):
    version='college_distilbert_log_v1'
    def __init__(self,folder,device='cpu',cap=504):
        super().__init__()
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        folder=Path(folder)
        if hashlib.sha256((folder/'model.safetensors').read_bytes()).hexdigest()!='145686ac89c3ae6e7567b8b930ddf58c7e1bf4fe96e3bbc6a2d006748b1f1863':
            raise ValueError('Unexpected checkpoint')
        self.device=device
        self.cap=cap
        self.token=AutoTokenizer.from_pretrained(folder,local_files_only=True)
        self.model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,use_safetensors=True).to(device).eval()
        self.offset=np.array(json.loads((folder/'training.json').read_text())['log_residual_offsets'])
    def predict_rich(self,**kw):
        kw['max_output_tokens']=self.cap
        return super().predict_rich(**kw)
    def _predict_uncached(self,*,prompt_text,**kw):
        import torch
        if not prompt_text:raise ValueError('Semantic replay needs prompt text')
        with torch.inference_mode():
            x=self.token(prompt_text,return_tensors='pt',truncation=True,max_length=192).to(self.device)
            v=self.model(**x).logits.flatten()[0].clamp(0,7).item()
        lo,mid,hi=map(float,np.clip(np.expm1(v+self.offset),1,self.cap))
        return PredictionOutput(mid,lo,mid,hi,mid,(hi-lo)/mid,self.version)

def semantic_scheduler(kv,cost_model,folder,device='cpu'):
    return make_scheduler('harp',kv,cost_model=cost_model,predictor=CollegePredictor(folder,device),ttft_slo=1.,tpot_slo=.05)
