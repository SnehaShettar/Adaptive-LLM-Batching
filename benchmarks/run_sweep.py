"""All experiments used in the report. Writes CSVs into results/.

    python benchmarks/run_sweep.py            # everything (~5-10 min, uses all cores)
    python benchmarks/run_sweep.py --quick    # fewer points, for a smoke test

Experiments
  E1 load sweep        : 5 schedulers x request rates            (main scenario)
  E2 budget robustness : fixed budgets vs adaptive, 3 scenarios   (why "adaptive")
  E3 burstiness        : CV of arrivals 1..4 at fixed mean rate
  E4 ablation          : switch off each adaptive mechanism
  E5 timeline          : per-step trace for one run (budget, queue, KV usage)
"""
from __future__ import annotations

import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor

from common import RESULTS, SCENARIOS, simulate, write_csv


def _job(args):
    scenario, sched, rate, kw, extra = args
    row = simulate(scenario, sched, rate, **kw)
    row.update(extra)
    return row


def _map(jobs):
    with ProcessPoolExecutor() as ex:
        return list(ex.map(_job, jobs))


def e1_load_sweep(quick):
    sc = "a100_llama7b_chat"
    rates = SCENARIOS[sc]["rates"][::2] if quick else SCENARIOS[sc]["rates"]
    jobs = []
    for name in ["static", "dynamic", "continuous", "chunked", "adaptive"]:
        for rate in rates:
            if name in ("static", "dynamic") and rate > 3:
                continue          # hopelessly overloaded; takes long to simulate
            jobs.append((sc, name, rate, {"duration": 300}, {"label": name}))
    return _map(jobs)


def e2_budget_robustness(quick):
    jobs = []
    budgets = [128, 256, 512, 1024, 2048]
    for sc, spec in SCENARIOS.items():
        rate = spec["high"]
        for b in budgets:
            jobs.append((sc, "chunked", rate, {"duration": 300, "token_budget": b},
                         {"label": f"fixed {b}", "budget": b}))
        jobs.append((sc, "adaptive", rate, {"duration": 300}, {"label": "adaptive", "budget": -1}))
        jobs.append((sc, "continuous", rate, {"duration": 300}, {"label": "continuous", "budget": 0}))
    return _map(jobs)


def e3_burstiness(quick):
    sc, rate = "a100_llama7b_chat", 4.0
    jobs = []
    for cv in ([1, 3] if quick else [1, 2, 3, 4]):
        for name, kw in [("continuous", {}), ("chunked", {"token_budget": 256}), ("adaptive", {})]:
            jobs.append((sc, name, rate, dict(duration=300, burstiness=cv, **kw), {"label": name}))
    return _map(jobs)


def e4_ablation(quick):
    sc, rate = "a100_llama7b_chat", 5.0
    variants = [
        ("adaptive (full)", {}),
        ("- SJF/aging (FCFS)", {"priority": "fcfs"}),
        ("- memory reserve", {"mem_reserve": 0.0}),
        ("- catch-up mode", {"pressure_threshold": 1e9}),
        ("knee -> AIMD controller", {"controller": "aimd"}),
        ("knee -> fixed 512", {"controller": "fixed", "init_budget": 512}),
        ("cost model 30% off", {"_miscal": 0.7}),
    ]
    jobs = []
    for seed in ([0] if quick else [0, 1, 2]):
        for label, kw in variants:
            kw = dict(kw)
            if "_miscal" in kw:
                from adaptbatch.cost_model import CostModel
                f = kw.pop("_miscal")
                base = SCENARIOS[sc]["cost"]
                g = copy.deepcopy(base.gpu)
                g.mfu *= f
                kw["cost_model"] = CostModel(g, base.model, base.mem_util)
            jobs.append((sc, "adaptive", rate, dict(duration=300, seed=seed, **kw), {"label": label}))
    return _map(jobs)


def e5_timeline():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from adaptbatch.engine import SimExecutor, run
    from adaptbatch.kv_cache import BlockManager
    from adaptbatch.schedulers import make_scheduler
    from adaptbatch.workload import WorkloadConfig, generate
    sc = SCENARIOS["a100_llama7b_chat"]
    cost = sc["cost"]
    # light load -> burst -> light load, to watch the controller react
    reqs = generate(WorkloadConfig(rate=2.0, duration=60, seed=11))
    burst = generate(WorkloadConfig(rate=8.0, duration=30, seed=12))
    tail = generate(WorkloadConfig(rate=2.0, duration=60, seed=13))
    for r in burst:
        r.arrival_time += 60
    for r in tail:
        r.arrival_time += 90
    allr = reqs + burst + tail
    for i, r in enumerate(sorted(allr, key=lambda r: r.arrival_time)):
        r.req_id = i
    rows = []
    for name, kw in [("adaptive", {"cost_model": cost}), ("chunked", {"token_budget": 256}),
                     ("continuous", {})]:
        kv = BlockManager(cost.num_blocks(16), 16)
        res = run(make_scheduler(name, kv, **kw), copy.deepcopy(allr), SimExecutor(cost))
        for s in res.steps:
            rows.append({"scheduler": name, "t": s.t, "dur": s.dur, "tokens": s.num_tokens,
                         "prefill": s.prefill_tokens, "decode": s.num_decode,
                         "running": s.num_running, "waiting": s.num_waiting,
                         "kv_util": s.kv_util, "budget": s.budget or 0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="1,2,3,4,5")
    a = ap.parse_args()
    todo = set(a.only.split(","))
    os.makedirs(RESULTS, exist_ok=True)
    if "1" in todo:
        write_csv(e1_load_sweep(a.quick), os.path.join(RESULTS, "e1_load_sweep.csv")); print("E1 done")
    if "2" in todo:
        write_csv(e2_budget_robustness(a.quick), os.path.join(RESULTS, "e2_budget.csv")); print("E2 done")
    if "3" in todo:
        write_csv(e3_burstiness(a.quick), os.path.join(RESULTS, "e3_burst.csv")); print("E3 done")
    if "4" in todo:
        write_csv(e4_ablation(a.quick), os.path.join(RESULTS, "e4_ablation.csv")); print("E4 done")
    if "5" in todo:
        write_csv(e5_timeline(), os.path.join(RESULTS, "e5_timeline.csv")); print("E5 done")


if __name__ == "__main__":
    main()
