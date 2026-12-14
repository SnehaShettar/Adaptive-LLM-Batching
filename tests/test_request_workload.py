import numpy as np

from adaptbatch.request import Request
from adaptbatch.workload import WorkloadConfig, generate, summarize


def test_prefill_then_decode_accounting():
    r = Request(0, 0.0, prompt_len=10, output_len=3)
    assert r.pending == 10 and r.in_prefill
    assert r.advance(4) is False          # chunk 1 of prompt
    assert r.advance(6) is True           # rest of prompt -> sample first token
    r.append_token(1.0)
    assert r.pending == 1 and not r.in_prefill
    assert r.advance(1) is True
    r.append_token(1.1)
    assert r.advance(1) is True
    r.append_token(1.2)
    assert r.is_finished
    r.finish_time = 1.2
    assert abs(r.tpot - 0.1) < 1e-9 and r.ttft == 1.0


def test_preemption_recomputes_everything():
    r = Request(0, 0.0, prompt_len=8, output_len=10)
    r.advance(8); r.append_token(1.0)
    r.advance(1); r.append_token(1.1)
    r.preempt()
    assert r.num_computed == 0 and r.pending == 10   # 8 prompt + 2 generated
    assert r.advance(10) is True                    # recompute samples next token


def test_workload_rate_and_lengths():
    reqs = generate(WorkloadConfig(rate=5, duration=400, seed=1))
    s = summarize(reqs)
    assert 4.3 < s["observed_rate"] < 5.7
    assert all(r.prompt_len >= 4 and r.output_len >= 4 for r in reqs)
    assert {r.task for r in reqs} == {"chat", "summarize", "code"}


def test_bursty_has_higher_variance():
    a = generate(WorkloadConfig(rate=5, num_requests=3000, seed=2))
    b = generate(WorkloadConfig(rate=5, num_requests=3000, burstiness=3.0, seed=2))
    ga = np.diff([r.arrival_time for r in a])
    gb = np.diff([r.arrival_time for r in b])
    assert gb.std() / gb.mean() > 2 * ga.std() / ga.mean()
