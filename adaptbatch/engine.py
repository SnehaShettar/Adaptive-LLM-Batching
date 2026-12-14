"""Serving engine: the iteration loop shared by every scheduler and executor.

    while there is work:
        deliver arrived requests to the scheduler
        out = scheduler.schedule(now)
        if nothing to run: jump the clock to the next arrival / timeout
        step_time, sampled = executor.execute(out)
        now += step_time
        apply tokens, sample, detect finished requests
        scheduler.on_step_end(...)

Executors
---------
* ``SimExecutor`` asks the roofline ``CostModel`` how long the step would take.
* ``adaptbatch.gpu.executor.TorchExecutor`` really runs the model and returns the
  measured (cuda-synchronised) time. The engine keeps a *virtual clock* in both
  cases, so arrivals are replayed exactly and results are reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

from .cost_model import CostModel
from .request import Request
from .schedulers.base import Scheduler, SchedulerOutput


class Executor(Protocol):
    def execute(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]:
        """Run one iteration. Returns (seconds, {req_id: sampled_token_id})."""


class SimExecutor:
    def __init__(self, cost: CostModel):
        self.cost = cost

    def execute(self, out: SchedulerOutput) -> Tuple[float, Dict[int, int]]:
        items = [(it.num_tokens, it.req.num_computed) for it in out.items]
        return self.cost.step_time(items, out.pad_tokens, out.pad_ctx), {}

    def release(self, req: Request) -> None:
        pass


@dataclass
class StepRecord:
    t: float
    dur: float
    num_tokens: int
    prefill_tokens: int
    num_decode: int
    num_running: int
    num_waiting: int
    kv_util: float
    preempted: int
    budget: Optional[int] = None


@dataclass
class RunResult:
    scheduler: str
    requests: List[Request]
    steps: List[StepRecord] = field(default_factory=list)
    end_time: float = 0.0
    timed_out: bool = False


def run(scheduler: Scheduler, requests: List[Request], executor,
        max_time: Optional[float] = None, record_steps: bool = True) -> RunResult:
    arrivals = sorted(requests, key=lambda r: r.arrival_time)
    i, now = 0, 0.0
    steps: List[StepRecord] = []
    timed_out = False

    while i < len(arrivals) or scheduler.has_unfinished():
        while i < len(arrivals) and arrivals[i].arrival_time <= now:
            scheduler.add_request(arrivals[i], now)
            i += 1
        scheduler.draining = i >= len(arrivals)

        if max_time is not None and now > max_time:
            timed_out = True
            break

        out = scheduler.schedule(now)
        if out.empty:
            candidates = []
            if i < len(arrivals):
                candidates.append(arrivals[i].arrival_time)
            if out.wake_at is not None and out.wake_at > now:
                candidates.append(out.wake_at)
            if not candidates:
                if scheduler.has_unfinished() and not scheduler.draining:
                    raise RuntimeError("scheduler idle with work pending")
                if scheduler.has_unfinished():
                    # draining just flipped on; give the scheduler one more chance
                    out = scheduler.schedule(now)
                    if out.empty:
                        raise RuntimeError("deadlock: requests can never be scheduled")
                else:
                    break
            else:
                now = max(now, min(candidates))
                continue

        for r in out.preempted:
            if hasattr(executor, "release"):
                executor.release(r)

        dur, sampled = executor.execute(out)
        now += dur
        finished: List[Request] = []
        for it in out.items:
            r = it.req
            if r.advance(it.num_tokens):
                r.append_token(now, sampled.get(r.req_id, 0))
                if r.is_finished:
                    finished.append(r)
        completed = scheduler.on_step_end(now, out, dur, finished)
        for r in completed:
            if hasattr(executor, "release"):
                executor.release(r)

        if record_steps:
            steps.append(StepRecord(
                t=now, dur=dur, num_tokens=out.num_tokens,
                prefill_tokens=out.num_prefill_tokens, num_decode=out.num_decode,
                num_running=len(scheduler.running), num_waiting=len(scheduler.waiting),
                kv_util=scheduler.kv.utilization, preempted=len(out.preempted),
                budget=scheduler.stats().get("budget")))

    return RunResult(scheduler.name, requests, steps, now, timed_out)
