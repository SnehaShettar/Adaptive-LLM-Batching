"""Continuous (iteration-level) batching – Orca / vLLM v0 style.

Scheduling decisions are made every iteration instead of every batch:
* a finished request leaves immediately and its KV blocks are reused;
* new requests join as soon as memory allows.

Policy (mirrors vLLM's default scheduler):
1. If requests are waiting and fit (KV blocks, max_num_seqs, max_batched_tokens),
   run a **prefill-only** step for them, FCFS.
2. Otherwise run a **decode** step for all running requests.
3. If the decode step needs a new block and none is free, preempt the most recently
   admitted request (recompute later).

Weakness we target: a long prefill step stalls every running decode
("generation stall"), so time-per-output-token spikes under load.
"""
from __future__ import annotations

from .base import ScheduledItem, Scheduler, SchedulerOutput


class ContinuousBatchScheduler(Scheduler):
    name = "continuous"

    def __init__(self, kv, max_num_seqs: int = 256, max_batched_tokens: int = 8192,
                 watermark: float = 0.01, **kw):
        super().__init__(kv, max_num_seqs=max_num_seqs, **kw)
        self.max_batched_tokens = max_batched_tokens
        self.watermark_blocks = int(watermark * kv.num_blocks)

    def _try_prefill(self, now: float, out: SchedulerOutput) -> None:
        budget = self.max_batched_tokens
        while self.waiting:
            r = self.waiting[0]
            n = r.pending
            if out.items and n > budget:
                break
            if len(self.running) >= self.max_num_seqs:
                break
            if not self.kv.can_grow(r.req_id, r.known_tokens, reserve=self.watermark_blocks):
                break
            self.waiting.pop(0)
            self.kv.grow(r.req_id, r.known_tokens)
            self._start(r, now)
            out.items.append(ScheduledItem(r, n))
            budget -= n

    def _decode(self, out: SchedulerOutput) -> None:
        # make room: every running request may need one more block
        i = 0
        while i < len(self.running):
            r = self.running[i]
            if self.kv.can_grow(r.req_id, r.num_computed + 1):
                self.kv.grow(r.req_id, r.num_computed + 1)
                i += 1
                continue
            victim = self.running[-1]        # latest admitted
            self._preempt(victim, out)
            if victim is r:
                continue                      # r itself was evicted; index unchanged
        for r in self.running:
            out.items.append(ScheduledItem(r, 1))

    def schedule(self, now: float) -> SchedulerOutput:
        out = SchedulerOutput()
        if self.waiting:
            self._try_prefill(now, out)
            if out.items:
                return out
        self._decode(out)
        return out
