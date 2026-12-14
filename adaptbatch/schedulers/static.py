"""Request-level batching baselines: static and dynamic.

Both form a batch, then run it *to completion* before looking at the queue again –
exactly what happens when you serve with HuggingFace ``model.generate()`` on a
padded batch.

* Static batching waits until ``batch_size`` requests are queued.
* Dynamic batching (Triton, TF-Serving) also dispatches when the oldest request has
  waited ``max_wait`` seconds, so light traffic is not stuck.

Costs we model faithfully:
* prompts are padded to the longest prompt in the batch;
* a request that finishes early keeps occupying its slot (and compute) until the
  longest request in the batch is done – *head-of-line blocking*;
* KV memory is reserved for ``prompt + max_new_tokens`` up front (contiguous
  allocation), because the output length is unknown;
* responses are returned when the whole batch completes.
"""
from __future__ import annotations

import math
from typing import List

from ..kv_cache import blocks_for
from ..request import Request, State
from .base import ScheduledItem, Scheduler, SchedulerOutput


class StaticBatchScheduler(Scheduler):
    name = "static"

    def __init__(self, kv, batch_size: int = 16, max_wait: float = math.inf,
                 max_new_tokens: int = 1500, **kw):
        super().__init__(kv, **kw)
        self.batch_size = batch_size
        self.max_wait = max_wait
        self.max_new_tokens = max_new_tokens
        self.batch: List[Request] = []

    def _reserve_tokens(self, r: Request) -> int:
        return r.prompt_len + self.max_new_tokens

    def _form_batch(self, now: float) -> bool:
        if not self.waiting:
            return False
        oldest_wait = now - self.waiting[0].arrival_time
        ready = (len(self.waiting) >= self.batch_size or oldest_wait >= self.max_wait
                 or self.draining)
        if not ready:
            return False
        for r in list(self.waiting):
            if len(self.batch) >= self.batch_size:
                break
            need = blocks_for(self._reserve_tokens(r), self.kv.block_size)
            if need > self.kv.num_free:
                break
            self.kv.grow(r.req_id, self._reserve_tokens(r))
            self.waiting.remove(r)
            self._start(r, now)
            self.batch.append(r)
        return bool(self.batch)

    def schedule(self, now: float) -> SchedulerOutput:
        out = SchedulerOutput()
        if not self.batch and not self._form_batch(now):
            if self.waiting and math.isfinite(self.max_wait):
                out.wake_at = self.waiting[0].arrival_time + self.max_wait
            return out

        active = [r for r in self.batch if not r.is_finished]
        done = [r for r in self.batch if r.is_finished]
        if any(r.in_prefill for r in active):
            # one padded prefill for the whole batch
            longest = max(r.pending for r in active)
            for r in active:
                out.items.append(ScheduledItem(r, r.pending))
                out.pad_tokens += longest - r.pending
        else:
            max_ctx = max(r.context_len for r in self.batch)
            for r in active:
                out.items.append(ScheduledItem(r, 1))
                out.pad_ctx += max_ctx - r.context_len
            out.pad_tokens += len(done)          # finished rows still computed
            out.pad_ctx += len(done) * max_ctx
        return out

    def on_step_end(self, now, out, step_time, finished):
        if self.batch and all(r.is_finished for r in self.batch):
            completed = list(self.batch)
            for r in completed:
                self._finish(r, now)       # whole batch returns together
            self.batch = []
            return completed
        return []


class DynamicBatchScheduler(StaticBatchScheduler):
    name = "dynamic"

    def __init__(self, kv, batch_size: int = 16, max_wait: float = 0.5, **kw):
        super().__init__(kv, batch_size=batch_size, max_wait=max_wait, **kw)
