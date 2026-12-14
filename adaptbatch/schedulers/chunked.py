"""Continuous batching with chunked prefill and a fixed token budget (Sarathi-Serve).

Every iteration carries at most ``token_budget`` tokens:

1. **Decode first** – every running request that is generating gets its 1 token.
2. **Continue partial prefills** – prompts already started get the next chunk.
3. **Admit new requests** – fill the remaining budget with prompt chunks.

Because a long prompt is split across several iterations and mixed with decodes,
running requests never stall behind a 4000-token prefill. The weakness: one fixed
budget is a compromise – too small wastes the GPU at low load and inflates TTFT,
too large brings back the stalls at high load. ``AdaptiveScheduler`` removes it.

Policy hooks (``_order_waiting``, ``_victim``, ``_admission_reserve``,
``_current_budget``) are overridden by the adaptive scheduler.
"""
from __future__ import annotations

from typing import List, Optional, Set

from ..request import Request
from .base import ScheduledItem, Scheduler, SchedulerOutput


class ChunkedPrefillScheduler(Scheduler):
    name = "chunked"

    def __init__(self, kv, token_budget: int = 512, max_num_seqs: int = 256,
                 watermark: float = 0.01, **kw):
        super().__init__(kv, max_num_seqs=max_num_seqs, **kw)
        self.token_budget = token_budget
        self.watermark_blocks = int(watermark * kv.num_blocks)

    # ---- policy hooks ------------------------------------------------------
    def _order_waiting(self, now: float) -> List[Request]:
        return list(self.waiting)                       # FCFS

    def _victim(self, candidates: List[Request]) -> Request:
        return candidates[-1]                           # newest admitted

    def _admission_reserve(self) -> int:
        return self.watermark_blocks

    def _current_budget(self, now: float, decodes: List[ScheduledItem]) -> int:
        return self.token_budget

    # ---- mechanics -----------------------------------------------------------
    def _ensure_blocks(self, r: Request, total: int, scheduled: Set[int],
                       out: SchedulerOutput) -> bool:
        """Grow r's blocks to `total` tokens, preempting unscheduled requests if needed."""
        while not self.kv.can_grow(r.req_id, total):
            cands = [x for x in self.running if x.req_id not in scheduled and x is not r]
            if not cands:
                return False
            self._preempt(self._victim(cands), out)
        self.kv.grow(r.req_id, total)
        return True

    def schedule(self, now: float) -> SchedulerOutput:
        out = SchedulerOutput()
        scheduled: Set[int] = set()

        # 1) decodes
        decoders = [r for r in self.running if not r.in_prefill]
        for r in decoders:
            if r not in self.running:            # was preempted as a victim above
                continue
            if self._ensure_blocks(r, r.num_computed + 1, scheduled, out):
                out.items.append(ScheduledItem(r, 1))
                scheduled.add(r.req_id)
            else:
                self._preempt(r, out)

        budget = self._current_budget(now, out.items)
        left = max(0, budget - len(out.items))

        # 2) continue partial prefills
        for r in [x for x in self.running if x.in_prefill and x.req_id not in scheduled]:
            if left <= 0:
                break
            chunk = min(r.pending, left)
            if not self.kv.can_grow(r.req_id, r.num_computed + chunk):
                break
            self.kv.grow(r.req_id, r.num_computed + chunk)
            out.items.append(ScheduledItem(r, chunk))
            scheduled.add(r.req_id)
            left -= chunk

        # 3) admit new requests
        reserve = self._admission_reserve()
        for r in self._order_waiting(now):
            if left <= 0 or len(self.running) >= self.max_num_seqs:
                break
            chunk = min(r.pending, left)
            if not self.kv.can_grow(r.req_id, r.num_computed + chunk, reserve=reserve):
                break
            self.waiting.remove(r)
            self.kv.grow(r.req_id, r.num_computed + chunk)
            self._start(r, now)
            out.items.append(ScheduledItem(r, chunk))
            scheduled.add(r.req_id)
            left -= chunk
        return out

    def stats(self) -> dict:
        return {"budget": self.token_budget}
