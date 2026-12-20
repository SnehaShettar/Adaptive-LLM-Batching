from adaptbatch.v3_results import college_runs, training_records
from experiments.college.offline import calculate, ROOT


def test_v3_archive():
    groups=college_runs(ROOT.parent)
    assert len(groups)==6 and all(len(g['rows'])==7 for g in groups.values())
    data=groups['RTX 30 req/s · CV 1 · 2048 blocks']['rows']
    assert round(next(x['throughput_tok_s'] for x in data if x['scheduler']=='harp'),2)==2365.21
    record,=training_records(ROOT.parent)
    assert round(record['evaluation_metrics']['spearman'],4)==.7617


def test_v3_offline():
    r=calculate()
    assert (r['negative'],r['rounds'])==(21,31)
    assert r['errors']['mixed']['n']==26
    assert r['errors']['all']['n']==566
    assert round(r['errors']['all']['constant_mape_pct'],2)==2.54
