"""Adaptive batching and request scheduling (our design).

Built on chunked-prefill continuous batching, with four adaptive mechanisms.

A. Roofline-knee batch sizing  (the "adaptive batching" part)
   A decode step is memory-bound: the GPU streams all weights + KV cache and its
   tensor cores sit mostly idle. Prompt (prefill) tokens added to the same step use
   those idle FLOPs almost for free – until compute time catches up with memory time.
   That crossover is the *knee*. Past the knee every extra prefill token makes all
   running requests slower. The knee moves every iteration (more running requests or
   longer contexts → more memory time → more room), so a fixed budget is always wrong
   somewhere. Each iteration we pick the largest prefill chunk for which predicted
   compute time ≤ knee_slack × predicted memory time.
   When the GPU is nearly idle (≤ 1 prompt pending and ≤ ``idle_decodes`` requests
   generating) we switch to *latency mode* and allow steps up to
   ``latency_frac × tpot_slo`` so a lone prompt finishes in one or two big steps
   (lower TTFT at light load, where the knee would be tiny).
   Predictions come from a latency model (the roofline cost model – calibrated by
   ``adaptbatch.gpu.profile`` on real hardware) multiplied by an online correction
   factor = EMA(measured / predicted), so a wrong model is corrected at run time.
   Alternative controllers for the ablation: ``"aimd"`` (TCP-style +add / ×cut on
   measured step time, model-free) and ``"fixed"``.

   SLO-pressure catch-up: if the oldest waiting request has used more than
   ``pressure_threshold`` of its TTFT budget, the knee is not keeping up with
   arriving prompts. We then go *past* the knee, up to ``latency_frac × tpot_slo``:
   decodes slow down a little (TPOT has slack) and prompts get through faster (TTFT
   was about to be violated). This is the trade the two SLOs let us make.
   It only pays off when compute is the bottleneck. If the KV cache is nearly full
   (> ``catchup_kv_limit``) memory is the bottleneck: admitting prompts faster just
   causes preemptions, so we stay at the knee.

B. Length-aware priority with aging  (the "request scheduling" part)
   score = predicted_remaining_work_seconds − aging · waiting_seconds   (lowest first)
   Shortest-predicted-job-first removes head-of-line blocking (a 40-token chat answer
   does not queue behind a 1000-token code answer); aging bounds how long a long
   request can be overtaken, so nothing starves.

C. Online output-length prediction
   Per-task EMA of observed output lengths (``predictor.py``) feeds B and D.

D. Memory-aware admission and victim choice
   Admission keeps free KV blocks for a fraction of the *predicted* growth of running
   requests, so we admit fewer requests that would later be preempted (preemption
   = recomputation = wasted GPU time). If preemption is unavoidable we evict the
   request with the most predicted remaining work.
"""
from __future__ import annotations

import math
from typing import List, Optional

from ..cost_model import CostModel, default_cost_model
from ..kv_cache import blocks_for
from ..predictor import OutputLengthPredictor
from ..request import Request
from .base import ScheduledItem
from .chunked import ChunkedPrefillScheduler


class AdaptiveScheduler(ChunkedPrefillScheduler):
    name = "adaptive"

    def __init__(self, kv, *,
                 cost_model: Optional[CostModel] = None,
                 controller: str = "roofline",       # "roofline" | "aimd" | "fixed"
                 knee_slack: float = 1.0,
                 tpot_slo: float = 0.10,
                 latency_frac: float = 0.6,
                 idle_decodes: int = 8,
                 ttft_slo: float = 2.0,
                 pressure_threshold: float = 0.25,
                 catchup_kv_limit: float = 0.5,
                 min_budget: int = 32, max_budget: int = 8192, init_budget: int = 256,
                 priority: str = "sjf_aging",         # "sjf_aging" | "fcfs"
                 aging: float = 2.0,
                 mem_reserve: float = 0.1,
                 predictor: Optional[OutputLengthPredictor] = None,
                 **kw):
        super().__init__(kv, token_budget=init_budget, **kw)
        self.cost = cost_model or default_cost_model()
        self.controller = controller
        self.knee_slack = knee_slack
        self.tpot_slo = tpot_slo
        self.latency_frac = latency_frac
        self.idle_decodes = idle_decodes
        self.ttft_slo = ttft_slo
        self.pressure_threshold = pressure_threshold
        self.catchup_kv_limit = catchup_kv_limit
        self.min_budget, self.max_budget = min_budget, max_budget
        self.priority = priority
        self.aging = aging
        self.mem_reserve = mem_reserve
        self.predictor = predictor or OutputLengthPredictor()
        self.correction = 1.0          # EMA of measured / predicted step time
        self.step_ema = 0.03
        self.mode = "latency"
        self._last_target = tpot_slo * latency_frac
        self._last_pred: Optional[float] = None

    # ---- C: prediction -----------------------------------------------------------
    def add_request(self, req: Request, now: float) -> None:
        req.predicted_output_len = self.predictor.predict(req.task)
        super().add_request(req, now)

    def _remaining_out(self, r: Request) -> float:
        pred = r.predicted_output_len or self.predictor.global_ema
        # already past the prediction: assume we are about half-way
        return max(pred - r.num_generated, 0.5 * r.num_generated, 1.0)

    def _work_seconds(self, r: Request) -> float:
        prefill_iters = math.ceil(r.pending / max(self.token_budget, 1))
        return (prefill_iters + self._remaining_out(r)) * self.step_ema

    # ---- B: priority ordering ------------------------------------------------------
    def _order_waiting(self, now: float) -> List[Request]:
        if self.priority == "fcfs":
            return list(self.waiting)
        return sorted(self.waiting,
                      key=lambda r: self._work_seconds(r) - self.aging * (now - r.arrival_time))

    # ---- D: memory-aware victim / admission ----------------------------------------
    def _victim(self, candidates: List[Request]) -> Request:
        if self.priority == "fcfs":
            return candidates[-1]
        return max(candidates, key=self._remaining_out)

    def _admission_reserve(self) -> int:
        if self.mem_reserve <= 0:
            return self.watermark_blocks
        bs = self.kv.block_size
        growth = 0
        for r in self.running:
            future = r.known_tokens + self._remaining_out(r)
            growth += max(0, blocks_for(int(future), bs) - self.kv.blocks_held(r.req_id))
        return self.watermark_blocks + int(self.mem_reserve * growth)

    # ---- A: adaptive budget ----------------------------------------------------------
    def _predict(self, decode_items, prefill_tokens: int) -> float:
        items = list(decode_items)
        if prefill_tokens > 0:
            items.append((prefill_tokens, 0))
        return self.cost.step_time(items) * self.correction

    def _fits(self, dec, p: int) -> bool:
        if self.mode == "throughput":
            items = dec + [(p, 0)] if p else dec
            _, comp, mem = self.cost.breakdown(items)
            return comp <= self.knee_slack * mem
        return self._predict(dec, p) <= self._last_target

    def _current_budget(self, now: float, decodes: List[ScheduledItem]) -> int:
        if self.controller != "roofline":
            return self.token_budget
        dec = [(1, it.req.num_computed) for it in decodes]
        backlog = len(self.waiting) + sum(1 for r in self.running if r.in_prefill)
        idle = backlog <= 1 and len(dec) <= self.idle_decodes
        pressure = 0.0
        if self.waiting:
            pressure = (now - min(r.arrival_time for r in self.waiting)) / self.ttft_slo
        compute_bound_queue = (pressure > self.pressure_threshold
                               and self.kv.utilization < self.catchup_kv_limit)
        if idle or compute_bound_queue:
            # lone prompt, or a queued request's TTFT is at risk: spend the slack we
            # have in the TPOT SLO to push prompts through faster
            self.mode = "latency" if idle else "catch-up"
            self._last_target = self.tpot_slo * self.latency_frac
        else:
            self.mode = "throughput"         # fill the step up to the roofline knee
        lo, hi = 0, self.max_budget          # binary search: largest chunk that fits
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._fits(dec, mid):
                lo = mid
            else:
                hi = mid - 1
        self.token_budget = int(min(self.max_budget, max(self.min_budget, len(dec) + lo)))
        return self.token_budget

    def schedule(self, now: float):
        out = super().schedule(now)
        if out.items:
            self._last_pred = self.cost.step_time(
                [(it.num_tokens, it.req.num_computed) for it in out.items])
        return out

    def on_step_end(self, now, out, step_time, finished):
        self.step_ema += 0.1 * (step_time - self.step_ema)
        if self._last_pred:
            ratio = step_time / self._last_pred
            self.correction += 0.05 * (ratio - self.correction)
        if self.controller == "aimd":
            target = self.tpot_slo * self.latency_frac
            if step_time > target:
                self.token_budget = max(self.min_budget, int(self.token_budget * 0.7))
            elif step_time < 0.9 * target and self.waiting:
                self.token_budget = min(self.max_budget, self.token_budget + 64)
        for r in finished:
            self.predictor.update(r.task, r.num_generated)
        return super().on_step_end(now, out, step_time, finished)

    def stats(self) -> dict:
        return {"budget": self.token_budget, "mode": self.mode}
