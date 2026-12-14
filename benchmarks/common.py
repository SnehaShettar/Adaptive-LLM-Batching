"""Shared experiment setup: hardware/model/workload scenarios and a runner."""
from __future__ import annotations

import copy
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adaptbatch.cost_model import CostModel, GPUSpec, ModelSpec  # noqa: E402
from adaptbatch.engine import SimExecutor, run  # noqa: E402
from adaptbatch.kv_cache import BlockManager  # noqa: E402
from adaptbatch.metrics import SLO, summarize  # noqa: E402
from adaptbatch.schedulers import make_scheduler  # noqa: E402
from adaptbatch.workload import DEFAULT_MIX, TaskProfile, WorkloadConfig, generate  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

A100 = GPUSpec()
L4 = GPUSpec(name="L4-24GB", peak_flops=121e12, mem_bw=300e9, mem_bytes=24e9)
LLAMA7B = ModelSpec()
TINYLLAMA = ModelSpec(name="TinyLlama-1.1B", n_params=1.1e9, n_layers=22, hidden=2048,
                      n_kv_heads=4, head_dim=64)

RAG_MIX: Dict[str, TaskProfile] = {
    "rag":  TaskProfile(0.7, 2500, 0.35, 120, 0.6),
    "chat": TaskProfile(0.3, 250, 0.8, 180, 0.7),
}

SCENARIOS = {
    "a100_llama7b_chat": dict(cost=CostModel(A100, LLAMA7B), mix=DEFAULT_MIX,
                              rates=[1, 2, 3, 3.5, 4, 4.5, 5, 5.5], high=5.0,
                              label="A100 + Llama-2-7B, mixed chat/summarize/code"),
    "a100_llama7b_rag":  dict(cost=CostModel(A100, LLAMA7B), mix=RAG_MIX,
                              rates=[1, 2, 3, 3.5, 4, 4.5, 5], high=4.0,
                              label="A100 + Llama-2-7B, long-prompt RAG"),
    "l4_tinyllama_chat": dict(cost=CostModel(L4, TINYLLAMA), mix=DEFAULT_MIX,
                              rates=[4, 8, 12, 16, 20, 24], high=20.0,
                              label="L4 + TinyLlama-1.1B, mixed chat"),
}


def simulate(scenario: str, scheduler: str, rate: float, duration: float = 300.0,
             seed: int = 0, burstiness: float = 1.0, slo: SLO = SLO(), **kw) -> dict:
    sc = SCENARIOS[scenario]
    cost: CostModel = sc["cost"]
    reqs = generate(WorkloadConfig(rate=rate, duration=duration, seed=seed,
                                   burstiness=burstiness, mix=sc["mix"]))
    kv = BlockManager(cost.num_blocks(16), 16)
    if scheduler == "adaptive":
        kw.setdefault("cost_model", cost)
    sched = make_scheduler(scheduler, kv, **kw)
    res = run(sched, copy.deepcopy(reqs), SimExecutor(cost), max_time=duration * 4)
    row = summarize(res, slo)
    row.update(scenario=scenario, rate=rate, burstiness=burstiness, seed=seed)
    return row


def write_csv(rows: List[dict], path: str) -> None:
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
