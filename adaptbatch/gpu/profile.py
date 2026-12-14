"""Measure the real GPU and calibrate the roofline cost model.

    python -m adaptbatch.gpu.profile --model gpt2 --out results/calibration.json

Two micro-benchmarks:
  1. prefill-only steps of p tokens        -> slope = seconds per token of compute
  2. decode-only steps, n requests x ctx    -> slope vs bytes moved = 1 / bandwidth
The fitted effective FLOP/s and bandwidth are written as a CostModel JSON. The
adaptive scheduler loads it (``--calibration``) to find the roofline knee of *your*
GPU, and the simulator can use it to predict your GPU at scale.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from ..cost_model import CostModel, GPUSpec, ModelSpec
from ..kv_cache import BlockManager
from ..request import Request
from ..schedulers.base import ScheduledItem, SchedulerOutput
from .executor import TorchExecutor, _sync
from .model import GPT2, load_hf_gpt2, random_model, tiny_config, GPTConfig


def model_spec(model: GPT2, dtype) -> ModelSpec:
    c = model.cfg
    return ModelSpec(name=f"gpt2-{c.n_layer}L-{c.n_embd}", n_params=float(c.n_params()),
                     n_layers=c.n_layer, hidden=c.n_embd, n_kv_heads=c.n_head,
                     head_dim=c.head_dim, dtype_bytes=torch.finfo(dtype).bits // 8)


def _time_step(ex: TorchExecutor, out: SchedulerOutput, reps: int) -> float:
    ts = []
    for _ in range(reps):
        dt, _ = ex.execute(out)
        ts.append(dt)
    return float(np.median(ts))


def profile(model: GPT2, device: str, dtype, reps: int = 5, block_size: int = 16):
    cfg = model.cfg
    kv = BlockManager(num_blocks=(cfg.n_positions // block_size + 1) * 70, block_size=block_size)
    ex = TorchExecutor(model, kv, device=device, dtype=dtype)
    spec = model_spec(model, dtype)
    rng = np.random.default_rng(0)

    def req(i, ctx, n):
        r = Request(i, 0.0, prompt_len=ctx + n, output_len=1,
                    prompt_ids=rng.integers(0, cfg.vocab_size, ctx + n).tolist())
        r.num_computed = ctx
        kv.grow(i, ctx + n)
        return r

    # warm-up (cuDNN / allocator)
    out = SchedulerOutput([ScheduledItem(req(0, 0, 64), 64)])
    _time_step(ex, out, 3)
    kv.free(0)

    prefill = []
    limit = cfg.n_positions - 8
    for p in sorted({min(x, limit) for x in [32, 64, 128, 256, 384, 512, 768, 1000]}):
        r = req(1, 0, p)
        prefill.append((p, _time_step(ex, SchedulerOutput([ScheduledItem(r, p)]), reps)))
        kv.free(1)

    decode = []
    for n in [1, 4, 16, 32, 64]:
        for ctx in [128, min(512, cfg.n_positions // 2)]:
            rs = [req(100 + i, ctx, 1) for i in range(n)]
            t = _time_step(ex, SchedulerOutput([ScheduledItem(r, 1) for r in rs]), reps)
            decode.append((n, ctx, t))
            for r in rs:
                kv.free(r.req_id)

    P = np.array(prefill)
    a_p, c_p = np.polyfit(P[:, 0], P[:, 1], 1)[::-1]          # t = a + c * tokens
    D = np.array(decode)
    bytes_ = spec.weight_bytes + D[:, 0] * D[:, 1] * spec.kv_bytes_per_token
    slope, a_d = np.polyfit(bytes_, D[:, 2], 1)
    slope = max(slope, 1e-15)
    eff_flops = 2 * spec.n_params / max(c_p, 1e-12)
    eff_bw = 1.0 / slope
    overhead = max(1e-5, min(a_p, a_d - spec.weight_bytes * slope))
    mem = torch.cuda.get_device_properties(0).total_memory if device.startswith("cuda") else 16e9
    name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
    gpu = GPUSpec(name=name, peak_flops=eff_flops, mem_bw=eff_bw, mem_bytes=float(mem),
                  mfu=1.0, bw_eff=1.0, step_overhead=float(overhead), per_seq_overhead=0.0)
    cm = CostModel(gpu, spec)
    fit = {"prefill": prefill, "decode": decode,
           "pred_prefill": [cm.step_time([(int(p), 0)]) for p, _ in prefill],
           "pred_decode": [cm.step_time([(1, int(c))] * int(n)) for n, c, _ in decode]}
    return cm, fit


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2", help="gpt2 | gpt2-medium | tiny-random")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results/calibration.json")
    a = ap.parse_args(argv)
    dtype = getattr(torch, a.dtype) if a.device != "cpu" else torch.float32
    model = (random_model(tiny_config(), a.device, dtype) if a.model == "tiny-random"
             else load_hf_gpt2(a.model, a.device, dtype))
    cm, fit = profile(model, a.device, dtype)
    cm.to_json(a.out)
    with open(a.out.replace(".json", "_raw.json"), "w") as f:
        json.dump(fit, f, indent=1)
    g = cm.gpu
    print(f"{g.name}: effective {g.peak_flops / 1e12:.1f} TFLOP/s, {g.mem_bw / 1e9:.0f} GB/s, "
          f"overhead {g.step_overhead * 1e3:.2f} ms")
    for (p, t), pr in zip(fit["prefill"], fit["pred_prefill"]):
        print(f"  prefill {p:5d} tok  measured {t * 1e3:7.2f} ms   model {pr * 1e3:7.2f} ms")
    for (n, c, t), pr in zip(fit["decode"], fit["pred_decode"]):
        print(f"  decode n={n:3d} ctx={c:4d}  measured {t * 1e3:7.2f} ms   model {pr * 1e3:7.2f} ms")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
