"""Version 2 Benchmarks & Ablation Runner.

Writes ONLY to new `results/v2_*.csv` files so historical v1 CSVs remain untouched.
"""
from __future__ import annotations

import copy
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from adaptbatch.cost_model import CostModel, GPUSpec, ModelSpec
from adaptbatch.engine import SimExecutor, run
from adaptbatch.kv_cache import BlockManager
from adaptbatch.metrics import SLO, summarize
from adaptbatch.schedulers import make_scheduler
from adaptbatch.workload import DEFAULT_MIX, WorkloadConfig, generate


def _write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_policy_comparison():
    cost = CostModel(GPUSpec(), ModelSpec())
    slo = SLO(ttft=2.0, tpot=0.10)
    rows = []
    for rate in [3.5, 4.0, 4.5, 5.0]:
        reqs = generate(WorkloadConfig(rate=rate, duration=180.0, seed=0, mix=DEFAULT_MIX))
        for sched in ["continuous", "chunked", "adaptive", "harp", "rl"]:
            kv = BlockManager(cost.num_blocks(16), 16)
            kw = {"cost_model": cost} if sched in ("adaptive", "harp", "rl") else {}
            if sched == "chunked":
                kw["token_budget"] = 512
            res = run(make_scheduler(sched, kv, **kw), copy.deepcopy(reqs), SimExecutor(cost), max_time=180.0 * 4)
            r = summarize(res, slo)
            r["rate"] = rate
            r["scenario"] = "a100_llama7b_chat"
            r["execution_mode"] = "discrete_event_simulation"
            rows.append(r)
            print(f"[cmp rate={rate}] {sched:<10} slo={r['slo_attainment']*100:5.1f}% ttft_p99={r['ttft_p99']:.3f}s itl_p99={r['itl_p99']*1000:.1f}ms pre={r['preemptions']}")
    _write_csv(rows, "results/v2_comparison.csv")


def run_harp_ablations():
    cost = CostModel(GPUSpec(), ModelSpec())
    slo = SLO(ttft=2.0, tpot=0.10)
    reqs = generate(WorkloadConfig(rate=5.0, duration=180.0, seed=1, mix=DEFAULT_MIX))
    variants = [
        ("adaptive (v1 baseline)", "adaptive", {}),
        ("harp (full)", "harp", {}),
        ("harp - semantic", "harp", {"use_semantic": False}),
        ("harp - ranking (FCFS)", "harp", {"use_ranking": False}),
        ("harp - uncertainty", "harp", {"use_uncertainty": False}),
        ("harp - residual", "harp", {"use_residual": False}),
        ("harp - risk KV", "harp", {"use_risk_kv": False}),
        ("harp - feedback", "harp", {"use_feedback": False}),
        ("harp - aging", "harp", {"use_aging": False}),
    ]
    rows = []
    for label, sched, kw in variants:
        kv = BlockManager(cost.num_blocks(16), 16)
        res = run(make_scheduler(sched, kv, cost_model=cost, **kw), copy.deepcopy(reqs), SimExecutor(cost), max_time=180.0 * 4)
        r = summarize(res, slo)
        r["variant"] = label
        r["rate"] = 5.0
        r["execution_mode"] = "discrete_event_simulation"
        rows.append(r)
        print(f"[ablation] {label:<24} slo={r['slo_attainment']*100:5.1f}% ttft_p99={r['ttft_p99']:.3f}s pre={r['preemptions']}")
    _write_csv(rows, "results/v2_ablation.csv")


if __name__ == "__main__":
    run_policy_comparison()
    run_harp_ablations()
