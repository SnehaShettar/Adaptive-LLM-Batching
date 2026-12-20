import lab,tempfile
from pathlib import Path
from adaptbatch.cost_model import default_cost_model
from adaptbatch.engine import SimExecutor
def check():
    cost=default_cost_model()
    with tempfile.TemporaryDirectory() as d:
        lab.out=Path(d)
        rows=[([(i,0)],cost.step_time([(i,0)])*1.1,.1) for i in range(1,20)]
        model=lab.fit(cost,rows[:15],rows[15:])
        for name in ['static','dynamic','continuous','chunked','adaptive','harp','harp_ridge']:
            cfg=lab.WorkloadConfig(rate=30,num_requests=10,seed=0,max_prompt=128,max_output=48,vocab_size=512)
            result=lab.run(lab.policy(name,lab.BlockManager(512,16),cost,model),lab.generate(cfg),SimExecutor(cost),max_time=300)
            assert lab.summarize(result)['completed']==10,name
            print(name,'OK')
if __name__=='__main__':check()
