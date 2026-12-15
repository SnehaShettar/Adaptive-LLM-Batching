"""Paged KV-cache block manager (the bookkeeping half of vLLM's PagedAttention).

GPU memory for the KV cache is cut into fixed-size *blocks* of ``block_size`` tokens.
Each request owns a *block table*: a list of physical block ids, in logical order.
Blocks need not be contiguous, so there is no external fragmentation, and at most
``block_size - 1`` slots per request are wasted (internal fragmentation).

The same manager is used by the simulator (pure accounting) and by the real GPU
engine, where the block ids index directly into the K/V tensors on the GPU.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List


class OutOfBlocks(RuntimeError):
    pass


def blocks_for(num_tokens: int, block_size: int) -> int:
    return (num_tokens + block_size - 1) // block_size


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # LIFO free list: recently freed blocks are reused first (cache friendly)
        self._free: List[int] = list(range(num_blocks - 1, -1, -1))
        self.tables: Dict[int, List[int]] = {}

    # ---- queries -----------------------------------------------------------
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    @property
    def utilization(self) -> float:
        return self.num_used / self.num_blocks

    def blocks_held(self, req_id: int) -> int:
        return len(self.tables.get(req_id, ()))

    def extra_blocks_needed(self, req_id: int, total_tokens: int) -> int:
        return max(0, blocks_for(total_tokens, self.block_size) - self.blocks_held(req_id))

    def can_grow(self, req_id: int, total_tokens: int, reserve: int = 0) -> bool:
        return self.extra_blocks_needed(req_id, total_tokens) <= self.num_free - reserve

    # ---- mutations ---------------------------------------------------------
    def grow(self, req_id: int, total_tokens: int) -> List[int]:
        """Ensure req_id holds enough blocks for total_tokens. Returns new block ids."""
        need = self.extra_blocks_needed(req_id, total_tokens)
        if need > self.num_free:
            raise OutOfBlocks(f"req {req_id} needs {need}, free {self.num_free}")
        table = self.tables.setdefault(req_id, [])
        new = [self._free.pop() for _ in range(need)]
        table.extend(new)
        return new

    def free(self, req_id: int) -> int:
        table = self.tables.pop(req_id, [])
        self._free.extend(reversed(table))
        return len(table)

    def table(self, req_id: int) -> List[int]:
        return self.tables.get(req_id, [])

    def check_invariants(self) -> None:
        used = [b for t in self.tables.values() for b in t]
        assert len(used) == len(set(used)), "block owned twice"
        assert len(used) + len(self._free) == self.num_blocks, "block leaked"
        assert not set(used) & set(self._free), "used block in free list"


@dataclass
class RiskAwareKVPolicy:
    """Adaptive quantile KV reservation policy (side-effect-free query)."""

    mode: str = "adaptive_quantile"   # none | fixed | quantile | adaptive_quantile
    base_reserve_frac: float = 0.06
    max_reserve_frac: float = 0.16
    uncertainty_weight: float = 0.50

    def compute_reserve_blocks(
        self,
        kv: BlockManager,
        running_requests: Iterable,
        *,
        watermark_blocks: int = 0,
        recent_preemption_rate: float = 0.0,
        slo_pressure: float = 0.0,
    ) -> int:
        if self.mode == "none":
            return watermark_blocks
        if self.mode == "fixed":
            return watermark_blocks + int(self.base_reserve_frac * kv.num_blocks)

        bs = kv.block_size
        median_growth = 0
        tail_growth = 0
        for r in running_requests:
            q50 = float(getattr(r, "predicted_q50", None) or getattr(r, "predicted_output_len", None) or 150.0)
            q90 = float(getattr(r, "predicted_q90", None) or (1.6 * q50))
            rem50 = max(q50 - r.num_generated, 0.4 * r.num_generated, 1.0)
            rem90 = max(q90 - r.num_generated, rem50)
            held = kv.blocks_held(r.req_id)
            median_growth += max(0, blocks_for(int(r.known_tokens + rem50), bs) - held)
            tail_growth += max(0, blocks_for(int(r.known_tokens + rem90), bs) - held)

        if self.mode == "quantile":
            raw = int(self.base_reserve_frac * median_growth + 0.10 * max(0, tail_growth - median_growth))
            return min(int(self.max_reserve_frac * kv.num_blocks), watermark_blocks + raw)

        # adaptive_quantile: relax reserve when GPU KV is mostly empty so GPU doesn't sit idle,
        # tighten when KV utilization rises or preemptions have occurred recently, and soften
        # slightly under extreme TTFT SLO pressure if headroom exists.
        util = kv.utilization
        util_scale = 0.25 if util < 0.35 else (0.7 + 0.8 * util)
        preempt_boost = 1.0 + min(1.5, recent_preemption_rate * 4.0)
        pressure_relief = 0.85 if (slo_pressure > 0.6 and util < 0.7) else 1.0
        eff_frac = self.base_reserve_frac * util_scale * preempt_boost * pressure_relief

        uncertainty_span = max(0, tail_growth - median_growth)
        reserve = int(eff_frac * median_growth + eff_frac * self.uncertainty_weight * uncertainty_span)
        cap = int(self.max_reserve_frac * kv.num_blocks)
        return min(cap, watermark_blocks + max(0, reserve))
