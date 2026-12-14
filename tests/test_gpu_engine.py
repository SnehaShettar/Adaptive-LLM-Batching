"""Correctness of the real paged/ragged engine (CPU, tiny random GPT-2)."""
import copy

import pytest

torch = pytest.importorskip("torch")

from adaptbatch.engine import run  # noqa: E402
from adaptbatch.gpu.executor import TorchExecutor  # noqa: E402
from adaptbatch.gpu.model import random_model, tiny_config  # noqa: E402
from adaptbatch.kv_cache import BlockManager  # noqa: E402
from adaptbatch.schedulers import make_scheduler  # noqa: E402
from adaptbatch.schedulers.base import ScheduledItem, SchedulerOutput  # noqa: E402
from adaptbatch.request import Request  # noqa: E402
from adaptbatch.workload import TaskProfile, WorkloadConfig, generate  # noqa: E402

CFG = tiny_config()


def greedy_reference(model, prompt, n_out):
    ids = list(prompt)
    for _ in range(n_out):
        logits = model.forward_dense(torch.tensor(ids))
        ids.append(int(logits[-1].argmax()))
    return ids[len(prompt):]


def test_ragged_prefill_matches_dense():
    model = random_model(CFG)
    kv = BlockManager(64, 8)
    ex = TorchExecutor(model, kv, device="cpu", dtype=torch.float32)
    g = torch.Generator().manual_seed(0)
    reqs = [Request(i, 0.0, n, 5, prompt_ids=torch.randint(0, CFG.vocab_size, (n,), generator=g).tolist())
            for i, n in enumerate([13, 5, 21])]
    out = SchedulerOutput()
    for r in reqs:
        kv.grow(r.req_id, r.prompt_len)
        out.items.append(ScheduledItem(r, r.prompt_len))
    rb, last = ex.build_batch(out)
    logits = model.forward_ragged(rb, ex.cache, last)
    for i, r in enumerate(reqs):
        ref = model.forward_dense(torch.tensor(r.prompt_ids))[-1]
        torch.testing.assert_close(logits[i], ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("sched,kw", [("continuous", {}),
                                      ("chunked", {"token_budget": 16}),
                                      ("adaptive", {})])
def test_engine_generation_equals_sequential_greedy(sched, kw):
    """Batched, chunked, preempted serving must produce the same tokens as one-by-one."""
    model = random_model(CFG)
    mix = {"chat": TaskProfile(1.0, 20, 0.5, 12, 0.5)}
    reqs = generate(WorkloadConfig(rate=1e5, num_requests=12, seed=1, mix=mix,
                                   max_prompt=60, max_output=30, vocab_size=CFG.vocab_size))
    kv = BlockManager(12, 8)          # 96 slots for 12 requests -> preemption + recompute
    ex = TorchExecutor(model, kv, device="cpu", dtype=torch.float32)
    s = make_scheduler(sched, kv, **kw)
    res = run(s, copy.deepcopy(reqs), ex)
    for r in res.requests:
        assert r.output_ids == greedy_reference(model, r.prompt_ids, r.output_len), r.req_id
    if sched == "continuous":
        assert sum(r.num_preemptions for r in res.requests) > 0, "test should exercise preemption"
