"""Serve a synthetic trace on the real GPU with any scheduler.

    python -m adaptbatch.gpu.run_real --scheduler all --rate 20 --num-requests 300
    python -m adaptbatch.gpu.run_real --model tiny-random --device cpu --num-requests 40   # smoke test

The trace is replayed on a virtual clock; each iteration really runs on the device
and the clock advances by its measured time. Lengths are scaled to fit GPT-2's
1024-token context.
"""
from __future__ import annotations

import argparse
import copy
import os

import torch

from ..cost_model import CostModel
from ..engine import run
from ..kv_cache import BlockManager
from ..metrics import SLO, format_table, summarize
from ..schedulers import make_scheduler
from ..workload import TaskProfile, WorkloadConfig, generate
from .executor import TorchExecutor
from .model import load_hf_gpt2, random_model, tiny_config
from .profile import profile

GPT2_MIX = {
    "chat":      TaskProfile(0.55, 120, 0.7, 100, 0.6),
    "summarize": TaskProfile(0.25, 500, 0.4, 50, 0.5),
    "code":      TaskProfile(0.20, 200, 0.5, 250, 0.5),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--scheduler", default="all",
                    help="static|dynamic|continuous|chunked|adaptive|all")
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--num-requests", type=int, default=300)
    ap.add_argument("--burstiness", type=float, default=1.0)
    ap.add_argument("--num-blocks", type=int, default=2048,
                    help="KV blocks of 16 tokens (limit it to create memory pressure)")
    ap.add_argument("--calibration", default=None, help="JSON from adaptbatch.gpu.profile")
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    dtype = getattr(torch, a.dtype) if a.device != "cpu" else torch.float32
    if a.model == "tiny-random":
        model = random_model(tiny_config(), a.device, dtype)
    else:
        model = load_hf_gpt2(a.model, a.device, dtype)
    max_ctx = model.cfg.n_positions
    reqs = generate(WorkloadConfig(rate=a.rate, num_requests=a.num_requests, seed=a.seed,
                                   burstiness=a.burstiness, mix=GPT2_MIX,
                                   max_prompt=max_ctx // 2, max_output=max_ctx // 2 - 8,
                                   vocab_size=model.cfg.vocab_size))

    if a.calibration and os.path.exists(a.calibration):
        cost = CostModel.from_json(a.calibration)
    else:
        print("profiling device to calibrate the cost model ...")
        cost, _ = profile(model, a.device, dtype)

    names = (["static", "dynamic", "continuous", "chunked", "adaptive"]
             if a.scheduler == "all" else [a.scheduler])
    slo = SLO(a.ttft_slo, a.tpot_slo)
    rows = []
    for name in names:
        kv = BlockManager(a.num_blocks, 16)
        kw = {"max_new_tokens": max_ctx // 2} if name in ("static", "dynamic") else {}
        if name == "adaptive":
            kw.update(cost_model=cost, tpot_slo=a.tpot_slo, ttft_slo=a.ttft_slo)
        ex = TorchExecutor(model, kv, device=a.device, dtype=dtype)
        res = run(make_scheduler(name, kv, **kw), copy.deepcopy(reqs), ex)
        rows.append(summarize(res, slo))
        print(f"done {name}: {rows[-1]['throughput_tok_s']:.0f} tok/s")
    print(format_table(rows))
    os.makedirs("results", exist_ok=True)
    import csv
    with open(f"results/real_{a.model}_{a.device.split(':')[0]}_r{a.rate:g}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
