"""Read-only college results. Never register or promote models on a read."""
import csv
import json
from pathlib import Path
from statistics import mean
from collections import defaultdict


def college_runs(results_dir):
    groups = defaultdict(list)
    for path in sorted((Path(results_dir)/'v3/runs').glob('*_full/comparison.csv')):
        with path.open(newline='') as f:
            for row in csv.DictReader(f):
                if row['valid']=='1' and row['completed']==row['num_requests']:
                    groups[(row['rate'],row['burstiness'],row['blocks'],row['scheduler'])].append(row)
    out = {}
    fields = ('throughput_tok_s','goodput_req_s','slo_attainment','ttft_p99','tpot_p99','itl_p99','preemptions')
    for (rate,cv,blocks,name), rows in sorted(groups.items()):
        if len(rows)!=3 or {x['seed'] for x in rows}!={'0','1','2'}:
            raise ValueError('Expected seeds 0, 1 and 2 for each V3 scenario')
        key = f'RTX {rate} req/s · CV {cv} · {blocks} blocks'
        entry = out.setdefault(key,dict(archived_historical=True,execution_mode='measured_trace_replay',
            source_file='results/v3/runs/*_full/comparison.csv',rows=[]))
        metrics = {k:round(mean(float(x[k]) for x in rows),8) for k in fields}
        entry['rows'].append(dict(scheduler=name,rate=rate,**metrics))
    return out


def training_records(results_dir):
    for path in (Path(results_dir)/'v3/runs').glob('*_train/training.json'):
        t=json.loads(path.read_text())
        yield dict(run_id=path.parent.name,artifact_type='output_length',model_family=t['base'],
                   dataset_version='four sources, 39952 prompts',hardware_target='RTX 4500 Ada',
                   evaluation_metrics=dict(mae=t['test_mae'],rmse=t['test_rmse'],spearman=t['test_spearman'],
                                           coverage_80=t['coverage_80']),provenance='V3 held-out test')
