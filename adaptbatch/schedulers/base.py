"""Scheduler interface shared by every policy.

The engine calls, in a loop:

    out = scheduler.schedule(now)         # decide what runs in the next iteration
    t   = executor.execute(out)           # simulator or real GPU
    ... engine advances tokens ...
    scheduler.on_step_end(now, out, t, finished)

A scheduler owns the ``waiting`` and ``running`` queues and the KV block manager.
It must make sure every scheduled request holds enough KV blocks *before* the step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..kv_cache import BlockManager
from ..request import Request, State


@dataclass
class ScheduledItem:
    req: Request
    num_tokens: int
    is_prefill: bool = field(init=False)

    def __post_init__(self) -> None:
        # decided *before* the step runs (the request's state changes after it)
        self.is_prefill = self.num_tokens > 1 or self.req.in_prefill


@dataclass
class SchedulerOutput:
    items: List[ScheduledItem] = field(default_factory=list)
    preempted: List[Request] = field(default_factory=list)
    pad_tokens: int = 0          # wasted compute (static batching padding)
    pad_ctx: int = 0             # wasted KV reads (static batching padding)
    wake_at: Optional[float] = None   # if empty: when to call schedule() again

    @property
    def empty(self) -> bool:
        return not self.items

    @property
    def num_tokens(self) -> int:
        return sum(i.num_tokens for i in self.items)

    @property
    def num_prefill_tokens(self) -> int:
        return sum(i.num_tokens for i in self.items if i.is_prefill)

    @property
    def num_decode(self) -> int:
        return sum(1 for i in self.items if not i.is_prefill)


class Scheduler:
    name = "base"

    def __init__(self, kv: BlockManager, max_num_seqs: int = 256):
        self.kv = kv
        self.max_num_seqs = max_num_seqs
        self.waiting: List[Request] = []
        self.running: List[Request] = []
        self.draining = False        # engine sets True once no more arrivals will come
        self.total_preemptions = 0

    # ---- engine hooks ------------------------------------------------------
    def add_request(self, req: Request, now: float) -> None:
        req.state = State.WAITING
        self.waiting.append(req)

    def schedule(self, now: float) -> SchedulerOutput:  # pragma: no cover
        raise NotImplementedError

    def on_step_end(self, now: float, out: SchedulerOutput, step_time: float,
                    finished: List[Request]) -> List[Request]:
        """Called after tokens were applied. Returns requests completed this step."""
        for r in finished:
            self._finish(r, now)
        return finished

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # ---- helpers for subclasses ----------------------------------------------
    def _start(self, req: Request, now: float) -> None:
        req.state = State.RUNNING
        if req.first_scheduled_time is None:
            req.first_scheduled_time = now
        self.running.append(req)

    def _finish(self, req: Request, now: float) -> None:
        req.state = State.FINISHED
        req.finish_time = now
        if req in self.running:
            self.running.remove(req)
        self.kv.free(req.req_id)

    def _preempt(self, req: Request, out: SchedulerOutput) -> None:
        """Recompute-style preemption: free KV, put back at the head of the queue."""
        self.kv.free(req.req_id)
        if req in self.running:
            self.running.remove(req)
        req.preempt()
        self.waiting.insert(0, req)
        out.preempted.append(req)
        self.total_preemptions += 1

    # used by the engine's step trace
    def stats(self) -> dict:
        return {}
