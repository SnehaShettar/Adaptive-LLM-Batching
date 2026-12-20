from pathlib import Path
import json,hashlib,random
import numpy as np

def train(args,out):
    import pandas as pd, torch
    from scipy.stats import spearmanr
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path=Path('real_multi_dataset_output_length.parquet')
    df=pd.read_parquet(path)
    assert df.prompt_hash.is_unique and (df.response_tokens>0).all() and not df.hit_max_tokens.any()
    data={s:df[df.split==s].reset_index(drop=True) for s in ['train','val','calibration','test']}
    assert all(len(v)>1 for v in data.values())
    torch.manual_seed(42)
    random.seed(42)
    base='distilbert-base-uncased'
    token=AutoTokenizer.from_pretrained(base)
    model=AutoModelForSequenceClassification.from_pretrained(base,num_labels=1).cuda()
    folder=Path('weights')/out.name
    folder.mkdir(parents=True,exist_ok=False)
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    meta=dict(base=base,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),counts={k:len(v) for k,v in data.items()},sources=df.source_dataset.value_counts().to_dict(),history=[],seed=42,max_len=192,target='log1p(response_tokens)',learning_rate=2e-5)
    def save():
        (out/'training.json').write_text(json.dumps(meta,indent=2))
    def batches(split):
        d=data[split]
        ids=list(range(len(d)))
        if split=='train':random.shuffle(ids)
        for i in range(0,len(ids),args.batch):
            part=d.iloc[ids[i:i+args.batch]]
            x=token(part.prompt_text.tolist(),padding=True,truncation=True,max_length=192,return_tensors='pt').to('cuda')
            yield x,torch.tensor(part.response_tokens.values,dtype=torch.float32,device='cuda')
    @torch.no_grad()
    def evaluate(split):
        model.eval()
        preds=[]
        for x,y in batches(split):
            preds.extend(model(**x).logits.flatten().clamp(0,7).cpu().tolist())
        return np.array(preds),data[split].response_tokens.to_numpy()
    best=float('inf')
    save()
    for epoch in range(args.epochs):
        model.train()
        for i,(x,y) in enumerate(batches('train')):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss=torch.nn.functional.smooth_l1_loss(model(**x).logits.flatten().float(),torch.log1p(y))
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            if i%100==0:print('epoch',epoch+1,'batch',i,'loss',loss.item())
        pred,y=evaluate('val')
        mae=float(np.abs(np.expm1(pred)-y).mean())
        meta['history'].append(dict(epoch=epoch+1,val_mae=mae))
        if mae<best:
            best=mae
            model.save_pretrained(folder,safe_serialization=True)
            token.save_pretrained(folder)
            meta['best_epoch']=epoch+1
        save()
    del opt,model
    model=AutoModelForSequenceClassification.from_pretrained(folder).cuda()
    pred,y=evaluate('calibration')
    shifts=np.quantile(np.log1p(y)-pred,[.1,.5,.9])
    pred,y=evaluate('test')
    lo,mid,hi=np.clip(np.expm1(pred[:,None]+shifts),1,1023).T
    meta.update(log_residual_offsets=shifts.tolist(),test_mae=float(abs(mid-y).mean()),test_rmse=float(np.sqrt(np.mean((mid-y)**2))),test_spearman=float(spearmanr(mid,y).statistic),coverage_80=float(np.mean((y>=lo)&(y<=hi))))
    save()
    (folder/'training.json').write_text(json.dumps(meta,indent=2))
    pd.DataFrame(dict(actual=y,q10=lo,q50=mid,q90=hi)).to_csv(out/'predictions.csv',index=False)
    print(meta,'Weights saved separately in',folder)
