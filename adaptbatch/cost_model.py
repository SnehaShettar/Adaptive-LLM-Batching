"""Roofline cost model for one GPU iteration of a decoder-only transformer.

One iteration runs a batch that may mix
  * prefill tokens (many tokens of one prompt, processed in parallel), and
  * decode tokens (one new token for each generating request).

Time is bounded by whichever resource saturates first:

    t_step = t_overhead + max( FLOPs / (peak_flops * mfu),
                               bytes  / (mem_bw     * bw_eff) )

FLOPs   ≈ 2 · N_params · tokens            (all the matrix multiplies)
        + 4 · layers · hidden · Σ context  (attention scores and weighted sum)
bytes   ≈ weights (read once per step)     <- the reason batching helps decode
        + KV cache read for every sequence + KV written for new tokens

A decode step for 1 request reads all 14 GB of a 7B model's weights to produce one
token: memory-bound. Batching 32 requests reads the weights once for 32 tokens, so
throughput rises almost linearly until compute or KV-cache reads take over. Prefill
of a long prompt is compute-bound. This asymmetry is what every scheduler here is
exploiting or fighting.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Iterable, Tuple


@dataclass
class GPUSpec:
    name: str = "A100-40GB"
    peak_flops: float = 312e12     # dense fp16 tensor-core FLOP/s
    mem_bw: float = 1.555e12       # HBM bytes/s
    mem_bytes: float = 40e9
    mfu: float = 0.55              # achievable fraction of peak FLOPs
    bw_eff: float = 0.80           # achievable fraction of peak bandwidth
    step_overhead: float = 0.004   # kernel launch + scheduling + sampling (s)
    per_seq_overhead: float = 2e-5 # per-sequence CPU work (s)


@dataclass
class ModelSpec:
    name: str = "Llama-2-7B"
    n_params: float = 6.7e9
    n_layers: int = 32
    hidden: int = 4096
    n_kv_heads: int = 32
    head_dim: int = 128
    dtype_bytes: int = 2

    @property
    def weight_bytes(self) -> float:
        return self.n_params * self.dtype_bytes

    @property
    def kv_bytes_per_token(self) -> float:
        # K and V, every layer
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.dtype_bytes


@dataclass
class CostModel:
    gpu: GPUSpec
    model: ModelSpec
    mem_util: float = 0.90         # fraction of GPU memory the server may use

    def kv_capacity_tokens(self) -> int:
        free = self.gpu.mem_bytes * self.mem_util - self.model.weight_bytes
        free -= 2e9                # activations / workspace
        return max(0, int(free // self.model.kv_bytes_per_token))

    def num_blocks(self, block_size: int) -> int:
        return self.kv_capacity_tokens() // block_size

    def step_time(self, items: Iterable[Tuple[int, int]],
                  pad_tokens: int = 0, pad_ctx: int = 0) -> float:
        """items: (num_new_tokens, context_before) for each scheduled sequence.

        pad_tokens / pad_ctx model wasted work from padding in static batching.
        """
        overhead, t_compute, t_memory = self.breakdown(items, pad_tokens, pad_ctx)
        return overhead + max(t_compute, t_memory)

    def breakdown(self, items: Iterable[Tuple[int, int]],
                  pad_tokens: int = 0, pad_ctx: int = 0) -> Tuple[float, float, float]:
        """Returns (overhead, compute_time, memory_time) for one iteration."""
        m, g = self.model, self.gpu
        tokens = 0
        attn_ctx = 0          # Σ over new tokens of the context they attend to
        kv_read = 0           # tokens of KV read
        n_seqs = 0
        for n, ctx in items:
            tokens += n
            attn_ctx += n * ctx + n * (n + 1) // 2
            kv_read += ctx + n
            n_seqs += 1
        tokens += pad_tokens
        kv_read += pad_ctx
        attn_ctx += pad_ctx
        if tokens == 0:
            return 0.0, 0.0, 0.0
        flops = 2 * m.n_params * tokens + 4 * m.n_layers * m.hidden * attn_ctx
        bytes_ = m.weight_bytes + kv_read * m.kv_bytes_per_token
        t_compute = flops / (g.peak_flops * g.mfu)
        t_memory = bytes_ / (g.mem_bw * g.bw_eff)
        return g.step_overhead + g.per_seq_overhead * n_seqs, t_compute, t_memory

    # ---- persistence (used by the GPU profiler to calibrate) ---------------
    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"gpu": asdict(self.gpu), "model": asdict(self.model),
                       "mem_util": self.mem_util}, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "CostModel":
        with open(path) as f:
            d = json.load(f)
        return cls(GPUSpec(**d["gpu"]), ModelSpec(**d["model"]), d.get("mem_util", 0.9))


def default_cost_model() -> CostModel:
    return CostModel(GPUSpec(), ModelSpec())
