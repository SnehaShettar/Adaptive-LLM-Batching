import copy

import pytest

from adaptbatch.cost_model import default_cost_model
from adaptbatch.engine import SimExecutor, run
from adaptbatch.kv_cache import BlockManager
from adaptbatch.metrics import summarize
from adaptbatch.schedulers import REGISTRY, make_scheduler
from adaptbatch.workload import WorkloadConfig, generate


def _run(name, reqs, num_blocks=None, **kw):
    cm = default_cost_model()
    kv = BlockManager(num_blocks or cm.num_blocks(16), 16)
    sched = make_scheduler(name, kv, **kw)
    res = run(sched, copy.deepcopy(reqs), SimExecutor(cm))
    kv.check_invariants()
    assert kv.num_used == 0, "blocks leaked after run"
    return res


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_request_completes_with_exact_length(name):
    reqs = generate(WorkloadConfig(rate=3, duration=40, seed=3))
    res = _run(name, reqs)
    assert all(r.finish_time is not None for r in res.requests)
    assert all(r.num_generated == r.output_len for r in res.requests)
    assert all(r.first_token_time >= r.arrival_time for r in res.requests)


def test_continuous_beats_static_on_latency():
    reqs = generate(WorkloadConfig(rate=3, duration=60, seed=4))
    s = summarize(_run("static", reqs, batch_size=8))
    c = summarize(_run("continuous", reqs))
    assert c["e2e_mean"] < s["e2e_mean"]
    assert c["throughput_tok_s"] >= 0.95 * s["throughput_tok_s"]


def test_preemption_under_memory_pressure_still_completes():
    reqs = generate(WorkloadConfig(rate=6, duration=30, seed=5))
    res = _run("continuous", reqs, num_blocks=400)
    assert sum(r.num_preemptions for r in res.requests) > 0
    assert all(r.num_generated == r.output_len for r in res.requests)
