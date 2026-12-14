import copy

from adaptbatch.cost_model import default_cost_model
from adaptbatch.engine import SimExecutor, run
from adaptbatch.kv_cache import BlockManager
from adaptbatch.metrics import summarize
from adaptbatch.predictor import OutputLengthPredictor
from adaptbatch.schedulers import make_scheduler
from adaptbatch.workload import WorkloadConfig, generate


def _run(name, reqs, **kw):
    cm = default_cost_model()
    kv = BlockManager(cm.num_blocks(16), 16)
    s = make_scheduler(name, kv, **kw)
    res = run(s, copy.deepcopy(reqs), SimExecutor(cm))
    assert kv.num_used == 0
    return s, res


def test_predictor_learns_task_means():
    p = OutputLengthPredictor(prior=200)
    for _ in range(50):
        p.update("code", 500)
        p.update("chat", 100)
    assert abs(p.predict("code") - 500) < 1 and abs(p.predict("chat") - 100) < 1
    assert p.predict("unknown") > 100


def test_chunked_never_exceeds_budget():
    reqs = generate(WorkloadConfig(rate=4, duration=40, seed=7))
    _, res = _run("chunked", reqs, token_budget=256)
    assert max(s.num_tokens for s in res.steps) <= 256
    assert all(r.num_generated == r.output_len for r in res.requests)


def test_adaptive_budget_moves_with_load():
    reqs = generate(WorkloadConfig(rate=4.5, duration=60, seed=8))
    _, res = _run("adaptive", reqs)
    budgets = {s.budget for s in res.steps}
    assert len(budgets) > 10                     # it really adapts
    assert all(r.num_generated == r.output_len for r in res.requests)


def test_adaptive_not_worse_than_continuous_under_load():
    reqs = generate(WorkloadConfig(rate=4.5, duration=120, seed=9))
    _, a = _run("adaptive", reqs)
    _, c = _run("continuous", reqs)
    sa, sc = summarize(a), summarize(c)
    assert sa["slo_attainment"] > sc["slo_attainment"]
    assert sa["itl_p99"] < sc["itl_p99"]


def test_aging_prevents_starvation():
    reqs = generate(WorkloadConfig(rate=5, duration=120, seed=10))
    _, res = _run("adaptive", reqs, aging=2.0)
    assert all(r.finish_time is not None for r in res.requests)
