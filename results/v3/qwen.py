def bench(args,out,append):
    import torch,time,statistics
    from transformers import AutoTokenizer,AutoModelForCausalLM
    name='Qwen/Qwen2.5-'+args.size+'B-Instruct'
    tok=AutoTokenizer.from_pretrained(name,padding_side='left')
    m=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float16).cuda().eval()
    with torch.inference_mode():
        for n in [1,2,4,8]:
            x=tok(['Explain GPU scheduling in one paragraph.']*n,return_tensors='pt',padding=True).to('cuda')
            for repeat in range(4):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start=time.perf_counter()
                y=m.generate(**x,min_new_tokens=64,max_new_tokens=64,do_sample=False,temperature=None,top_p=None,top_k=None)
                torch.cuda.synchronize()
                dt=time.perf_counter()-start
                if repeat:
                    row=dict(model=name,mode='HF_fixed_batch',batch=n,repeat=repeat,new_tokens=y.shape[1]-x.input_ids.shape[1],seconds=dt,output_tok_s=n*(y.shape[1]-x.input_ids.shape[1])/dt,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
                    print(row)
                    append('qwen.csv',row)
