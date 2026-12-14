"""Command-line entry point.

    python -m adaptbatch.cli simulate --scheduler adaptive --rate 4.5
    python -m adaptbatch.cli compare  --rate 4.5
"""
from __future__ import annotations

import argparse
import copy

from .cost_model import default_cost_model
from .engine import SimExecutor, run
from .kv_cache import BlockManager
from .metrics import SLO, by_task, format_table, summarize
from .schedulers import REGISTRY, make_scheduler
from .workload import WorkloadConfig, generate
from .workload import summarize as wl_summary


def _sim(name, reqs, cost, block_size, **kw):
    kv = BlockManager(cost.num_blocks(block_size), block_size)
    sched = make_scheduler(name, kv, **kw)
    return run(sched, copy.deepcopy(reqs), SimExecutor(cost), max_time=reqs[-1].arrival_time * 4)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="adaptbatch")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("simulate", "compare"):
        p = sub.add_parser(cmd)
        p.add_argument("--rate", type=float, default=4.0, help="requests per second")
        p.add_argument("--duration", type=float, default=300.0)
        p.add_argument("--burstiness", type=float, default=1.0, help="CV of inter-arrivals")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--block-size", type=int, default=16)
        p.add_argument("--ttft-slo", type=float, default=2.0)
        p.add_argument("--tpot-slo", type=float, default=0.10)
        if cmd == "simulate":
            p.add_argument("--scheduler", choices=sorted(REGISTRY), default="adaptive")
            p.add_argument("--token-budget", type=int, default=None)
    args = ap.parse_args(argv)

    cost = default_cost_model()
    reqs = generate(WorkloadConfig(rate=args.rate, duration=args.duration,
                                   burstiness=args.burstiness, seed=args.seed))
    slo = SLO(args.ttft_slo, args.tpot_slo)
    print(f"GPU {cost.gpu.name} | model {cost.model.name} | "
          f"KV capacity {cost.kv_capacity_tokens():,} tokens")
    print("workload:", {k: round(v, 2) for k, v in wl_summary(reqs).items()})

    names = [args.scheduler] if args.cmd == "simulate" else ["static", "dynamic", "continuous",
                                                              "chunked", "adaptive"]
    rows = []
    for name in names:
        kw = {}
        if args.cmd == "simulate" and args.token_budget and name in ("chunked",):
            kw["token_budget"] = args.token_budget
        res = _sim(name, reqs, cost, args.block_size, **kw)
        rows.append(summarize(res, slo))
        if args.cmd == "simulate":
            print("per task:", by_task(res))
    print(format_table(rows))


if __name__ == "__main__":
    main()
