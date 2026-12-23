"""HARP-Batch: Hardware-Aware Risk-Adaptive Predictive Batching scheduler.

Combines:
- Roofline-knee + learned residual step-latency estimation
- Semantic / quantile output-length prediction and relative ranking
- Risk-aware adaptive KV-cache block reservation
- Side-effect-free bounded candidate budget evaluation under a multi-objective
  SLO-aware cost function (TTFT risk, TPOT risk, KV pressure, preemption risk,
  progress gain, uncertainty penalty, and aging fairness)
- Deterministic fallback to AdaptiveScheduler (v1)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from ..cost_model import CostModel, ResidualLatencyModel, default_cost_model
from ..kv_cache import RiskAwareKVPolicy, blocks_for
from ..predictor import EMAOutputPredictorV2, OutputLengthPredictor
from ..request import Request
from .adaptive import AdaptiveScheduler
from .base import ScheduledItem, SchedulerOutput


@dataclass
class CandidateEvaluation:
    budget: int
    prefill_tokens: int
    decode_tokens: int
    predicted_step_s: float
    predicted_compute_s: float
    predicted_memory_s: float
    feasible: bool
    score: float
    ttft_risk: float = 0.0
    tpot_risk: float = 0.0
    kv_pressure: float = 0.0
    preemption_risk: float = 0.0
    reason: str = ""


class _ActiveRequests(list):
    """Ordered HARP queue. The scheduler only appends and removes live objects."""

    def __init__(self):
        super().__init__()
        self._active = {}

    def append(self, req):
        if req.req_id in self._active:
            raise ValueError("Duplicate running request ID")
        super().append(req)
        self._active[req.req_id] = req

    def __contains__(self, req):
        return self._active.get(req.req_id) is req

    def remove(self, req):
        if req not in self:
            raise ValueError("Unknown running request")
        super().remove(req)
        del self._active[req.req_id]


class HARPBatchScheduler(AdaptiveScheduler):
    name = "harp"

    def __init__(
        self,
        kv,
        *,
        cost_model: Optional[CostModel] = None,
        residual_model: Optional[ResidualLatencyModel] = None,
        risk_kv_policy: Optional[RiskAwareKVPolicy] = None,
        predictor: Optional[Any] = None,
        tpot_slo: float = 0.10,
        ttft_slo: float = 2.0,
        latency_frac: float = 0.65,
        min_budget: int = 32,
        max_budget: int = 8192,
        init_budget: int = 256,
        aging: float = 2.5,
        # Multi-objective weights
        w_ttft: float = 2.1,
        w_tpot: float = 1.0,
        w_kv: float = 0.5,
        w_preempt: float = 0.9,
        w_progress: float = 1.5,
        w_uncertainty: float = 0.25,
        w_fairness: float = 0.6,
        # Ablation switches (all True for full HARP-Batch)
        use_semantic: bool = True,
        use_ranking: bool = True,
        use_uncertainty: bool = True,
        use_residual: bool = True,
        use_risk_kv: bool = True,
        use_feedback: bool = True,
        use_aging: bool = True,
        **kw,
    ):
        pred_v2 = predictor if predictor is not None else EMAOutputPredictorV2()
        super().__init__(
            kv,
            cost_model=cost_model,
            tpot_slo=tpot_slo,
            ttft_slo=ttft_slo,
            latency_frac=latency_frac,
            min_budget=min_budget,
            max_budget=max_budget,
            init_budget=init_budget,
            aging=aging if use_aging else 0.0,
            predictor=pred_v2,
            **kw,
        )
        self.fast_cpu = os.environ.get("ADAPTBATCH_FAST_CPU") == "1"
        if self.fast_cpu:
            self.running = _ActiveRequests()
        self.residual = residual_model or ResidualLatencyModel(self.cost)
        self.risk_kv = risk_kv_policy or RiskAwareKVPolicy(
            mode="adaptive_quantile" if use_risk_kv else "fixed",
            base_reserve_frac=0.08 if use_risk_kv else 0.10,
        )
        self.w_ttft = w_ttft
        self.w_tpot = w_tpot
        self.w_kv = w_kv
        self.w_preempt = w_preempt
        self.w_progress = w_progress
        self.w_uncertainty = w_uncertainty
        self.w_fairness = w_fairness

        self.use_semantic = use_semantic
        self.use_ranking = use_ranking
        self.use_uncertainty = use_uncertainty
        self.use_residual = use_residual
        self.use_risk_kv = use_risk_kv
        self.use_feedback = use_feedback
        self.use_aging = use_aging

        self._recent_preemptions_ema = 0.0
        self._last_eval_overhead_ms = 0.0
        self._last_candidates: List[Dict[str, Any]] = []
        self._last_explanation = ""
        self._last_reserved_blocks = 0
        self._last_knee_tokens = 0
        self._last_slo_pressure = 0.0
        self._last_pred_step_s = 0.0
        self._last_pred_comp_s = 0.0
        self._last_pred_mem_s = 0.0

    # ---- Prediction & Uncertainty ----------------------------------------
    def add_request(self, req: Request, now: float) -> None:
        if self.use_semantic and hasattr(self.predictor, "predict_rich") and req.predicted_output_len is None:
            out = self.predictor.predict_rich(
                prompt_text=req.prompt_text or "",
                prompt_len=req.prompt_len,
                task=req.task,
                max_output_tokens=req.output_len,
            )
            req.predicted_output_len = out.expected_len
            req.predicted_q10 = out.q10
            req.predicted_q50 = out.q50
            req.predicted_q90 = out.q90
            req.predicted_rank = out.rank_score
            req.predicted_uncertainty = out.uncertainty
            req.predictor_version = out.predictor_version
        elif req.predicted_output_len is None:
            est = float(self.predictor.predict(req.task))
            req.predicted_output_len = est
            req.predicted_q10 = max(4.0, 0.5 * est)
            req.predicted_q50 = est
            req.predicted_q90 = 1.6 * est
            req.predicted_rank = est
            req.predicted_uncertainty = 0.5
        super(AdaptiveScheduler, self).add_request(req, now)

    def _risk_adjusted_remaining(self, r: Request) -> float:
        q50 = r.predicted_q50 or r.predicted_output_len or 150.0
        q90 = r.predicted_q90 or (1.6 * q50)
        eff = q50 + (0.35 * max(0.0, q90 - q50) if self.use_uncertainty else 0.0)
        return max(eff - r.num_generated, 0.5 * r.num_generated, 1.0)

    def _priority_key(self, r: Request, now: float) -> float:
        if not self.use_ranking:
            return r.arrival_time
        wait_s = max(0.0, now - r.arrival_time)
        prefill_iters = math.ceil(r.pending / max(self.token_budget, 1))
        rem_sec = (prefill_iters + self._risk_adjusted_remaining(r)) * max(self.step_ema, 1e-4)
        age_term = (self.aging * wait_s) if self.use_aging else 0.0
        prio_term = 0.5 * r.priority
        ttft_target = r.ttft_slo or self.ttft_slo
        slo_urg = 1.5 * max(0.0, (wait_s / max(ttft_target, 1e-3)) - 0.5)
        return rem_sec - age_term - prio_term - slo_urg

    def _order_waiting(self, now: float) -> List[Request]:
        if not self.use_ranking:
            return list(self.waiting)
        return sorted(self.waiting, key=lambda r: self._priority_key(r, now))

    def _victim(self, candidates: List[Request]) -> Request:
        if not self.use_ranking:
            return candidates[-1]
        # Prefer evicting requests with largest remaining quantile work and fewest prior preemptions
        return max(
            candidates,
            key=lambda r: self._risk_adjusted_remaining(r) / (1.0 + 0.5 * r.num_preemptions),
        )

    def _admission_reserve(self) -> int:
        if not self.use_risk_kv:
            return super()._admission_reserve()
        res = self.risk_kv.compute_reserve_blocks(
            self.kv,
            self.running,
            watermark_blocks=self.watermark_blocks,
            recent_preemption_rate=self._recent_preemptions_ema,
            slo_pressure=self._last_slo_pressure,
        )
        self._last_reserved_blocks = res
        return res

    # ---- Step-Time Model --------------------------------------------------
    def _predict_batch(self, items: List[Tuple[int, int]]) -> Tuple[float, float, float, float, float]:
        if self.use_residual:
            m = self.residual
            # The untrained residual is exactly zero. Keep learned models on
            # the original feature path and preserve online feedback.
            if self.fast_cpu and items and type(m) is ResidualLatencyModel and not m.is_learned:
                overhead, comp, mem = m.cost.breakdown(items)
                factor = m.online_correction
                pred = max(1e-6, max(1e-6, overhead + max(comp, mem)) * factor)
                return (pred, max(1e-6, pred * math.exp(m.q_low_log)),
                        max(pred, pred * math.exp(m.q_high_log)), comp * factor, mem * factor)
            return m.predict_step(items, kv_util=self.kv.utilization)
        ovh, comp, mem = self.cost.breakdown(items)
        t = (ovh + max(comp, mem)) * (self.correction if self.use_feedback else 1.0)
        return t, 0.85 * t, 1.2 * t, comp, mem

    def _roofline_knee_prefill(self, dec_items: List[Tuple[int, int]]) -> int:
        lo, hi = 0, self.max_budget
        while lo < hi:
            mid = (lo + hi + 1) // 2
            items = dec_items + ([(mid, 0)] if mid else [])
            _, _, _, comp, mem = self._predict_batch(items)
            if comp <= self.knee_slack * mem:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _slo_bounded_prefill(self, dec_items: List[Tuple[int, int]], target_step_s: float) -> int:
        lo, hi = 0, self.max_budget
        while lo < hi:
            mid = (lo + hi + 1) // 2
            items = dec_items + ([(mid, 0)] if mid else [])
            pred, _, q90_s, _, _ = self._predict_batch(items)
            eff_t = 0.65 * pred + 0.35 * q90_s if self.use_uncertainty else pred
            if eff_t <= target_step_s:
                lo = mid
            else:
                hi = mid - 1
        return lo

    # ---- Side-effect-free candidate simulation & scoring ------------------
    def _simulate_candidate(
        self,
        now: float,
        decodes: List[ScheduledItem],
        ordered_waiting: List[Request],
        partial_prefills: List[Request],
        reserve_blocks: int,
        prefill_budget: int,
    ) -> CandidateEvaluation:
        bs = self.kv.block_size
        free_blocks = self.kv.num_free
        left = prefill_budget
        batch_items: List[Tuple[int, int]] = [(1, it.req.num_computed) for it in decodes]
        extra_blocks = 0
        new_seqs = 0
        prefill_tok = 0
        max_wait_served = 0.0
        unc_sum = 0.0
        preempt_risk_sum = 0.0

        # Partial prefills first (already in running)
        for r in partial_prefills:
            if left <= 0:
                break
            chunk = min(r.pending, left)
            need = max(0, blocks_for(r.num_computed + chunk, bs) - self.kv.blocks_held(r.req_id))
            if extra_blocks + need > free_blocks:
                break
            extra_blocks += need
            batch_items.append((chunk, r.num_computed))
            prefill_tok += chunk
            left -= chunk

        # Waiting requests
        max_new_seqs = max(0, self.max_num_seqs - len(self.running))
        unserved_waits: List[float] = []
        for r in ordered_waiting:
            wait_s = max(0.0, now - r.arrival_time)
            if left <= 0 or new_seqs >= max_new_seqs:
                unserved_waits.append(wait_s)
                continue
            chunk = min(r.pending, left)
            need = blocks_for(r.num_computed + chunk, bs)
            if extra_blocks + need > max(0, free_blocks - reserve_blocks):
                unserved_waits.append(wait_s)
                continue
            extra_blocks += need
            new_seqs += 1
            batch_items.append((chunk, r.num_computed))
            prefill_tok += chunk
            left -= chunk
            max_wait_served = max(max_wait_served, wait_s)
            unc_sum += float(r.predicted_uncertainty or 0.5)
            # Preemption risk grows if request's upper quantile exceeds post-admission free blocks
            q90_blocks = blocks_for(int(r.prompt_len + (r.predicted_q90 or 150.0)), bs)
            if q90_blocks > max(1, free_blocks - extra_blocks):
                preempt_risk_sum += 0.5

        total_tokens = len(decodes) + prefill_tok
        if total_tokens == 0:
            return CandidateEvaluation(
                budget=len(decodes) + prefill_budget,
                prefill_tokens=0,
                decode_tokens=0,
                predicted_step_s=0.0,
                predicted_compute_s=0.0,
                predicted_memory_s=0.0,
                feasible=False,
                score=1e9,
                reason="empty batch",
            )

        pred_s, _, q90_s, comp_s, mem_s = self._predict_batch(batch_items)
        eff_step = 0.65 * pred_s + 0.35 * q90_s if self.use_uncertainty else pred_s

        # Normalized objective terms
        max_unserved_wait = max(unserved_waits) if unserved_waits else 0.0
        ttft_risk = min(3.0, (max_unserved_wait + eff_step) / max(self.ttft_slo, 1e-3))
        tpot_risk = min(3.0, eff_step / max(self.tpot_slo, 1e-3)) if decodes else 0.25 * min(2.0, eff_step / max(self.tpot_slo, 1e-3))
        new_kv_util = (self.kv.num_used + extra_blocks) / max(1, self.kv.num_blocks)
        kv_pressure = max(0.0, (new_kv_util - 0.65) / 0.35)
        preempt_risk = min(2.0, preempt_risk_sum / max(1, new_seqs or 1))
        total_pending = sum(r.pending for r in partial_prefills) + sum(r.pending for r in ordered_waiting)
        progress_gain = (prefill_tok / max(1, total_pending)) if total_pending > 0 else 1.0
        progress_gain += 0.25 * (len(decodes) / max(1, len(self.running) or 1))
        unc_pen = (unc_sum / max(1, new_seqs or 1)) if self.use_uncertainty else 0.0
        fairness_gain = min(2.0, max_wait_served / max(self.ttft_slo, 1e-3)) if self.use_aging else 0.0

        score = (
            self.w_ttft * ttft_risk
            + self.w_tpot * tpot_risk
            + self.w_kv * kv_pressure
            + self.w_preempt * preempt_risk
            - self.w_progress * progress_gain
            + self.w_uncertainty * unc_pen
            - self.w_fairness * fairness_gain
        )

        # Hard safety penalty if step latency severely breaks TPOT when many decodes run
        feasible = True
        reason = "feasible"
        if len(decodes) >= 4 and pred_s > 1.8 * self.tpot_slo and prefill_tok > 0:
            score += 5.0
            reason = "tpot_guard_penalized"

        return CandidateEvaluation(
            budget=len(decodes) + prefill_budget,
            prefill_tokens=prefill_tok,
            decode_tokens=len(decodes),
            predicted_step_s=pred_s,
            predicted_compute_s=comp_s,
            predicted_memory_s=mem_s,
            feasible=feasible,
            score=score,
            ttft_risk=ttft_risk,
            tpot_risk=tpot_risk,
            kv_pressure=kv_pressure,
            preemption_risk=preempt_risk,
            reason=reason,
        )

    def _current_budget(self, now: float, decodes: List[ScheduledItem]) -> int:
        t0 = time.perf_counter()
        dec_items = [(1, it.req.num_computed) for it in decodes]
        partial = [x for x in self.running if x.in_prefill]
        ordered = self._order_waiting(now)
        reserve = self._admission_reserve()

        pressure = 0.0
        if self.waiting:
            oldest = min(r.arrival_time for r in self.waiting)
            pressure = max(0.0, (now - oldest) / max(self.ttft_slo, 1e-3))
        self._last_slo_pressure = pressure

        knee = self._roofline_knee_prefill(dec_items)
        self._last_knee_tokens = knee

        slo_cap = self._slo_bounded_prefill(dec_items, self.tpot_slo * self.latency_frac)
        pending_total = sum(r.pending for r in partial) + sum(r.pending for r in ordered[:8])

        cand_prefills = {knee, slo_cap}
        if knee > 16 and pressure <= self.pressure_threshold:
            cand_prefills.add(max(1, knee // 2))
        if decodes and self.kv.utilization > 0.92:
            cand_prefills.add(0)
        if pending_total > 0 and (len(decodes) <= self.idle_decodes or pressure > self.pressure_threshold):
            cand_prefills.add(min(self.max_budget, pending_total))
            if ordered:
                cand_prefills.add(min(self.max_budget, ordered[0].pending))

        # Keep bounded (<= 6) distinct non-negative candidates
        unique_prefills = sorted({max(0, int(p)) for p in cand_prefills})[:6]
        evals: List[CandidateEvaluation] = [
            self._simulate_candidate(now, decodes, ordered, partial, reserve, p)
            for p in unique_prefills
        ]
        feasible = [e for e in evals if e.feasible]
        if not feasible:
            # Deterministic fallback to AdaptiveScheduler v1
            self.mode = "fallback_v1"
            self._last_eval_overhead_ms = (time.perf_counter() - t0) * 1000.0
            return super()._current_budget(now, decodes)

        best = min(feasible, key=lambda e: e.score)
        self._last_candidates = [asdict(e) for e in evals]
        self._last_pred_step_s = best.predicted_step_s
        self._last_pred_comp_s = best.predicted_compute_s
        self._last_pred_mem_s = best.predicted_memory_s

        if best.prefill_tokens == 0 and decodes:
            self.mode = "kv_protect"
        elif pressure > self.pressure_threshold and best.prefill_tokens > knee:
            self.mode = "catch_up"
        elif best.prefill_tokens >= pending_total and len(decodes) <= self.idle_decodes:
            self.mode = "latency"
        else:
            self.mode = "harp_balanced"

        self.token_budget = int(min(self.max_budget, max(self.min_budget, best.budget)))
        self._last_explanation = (
            f"HARP[{self.mode}] picked budget={self.token_budget} (prefill={best.prefill_tokens}, "
            f"decode={best.decode_tokens}, knee={knee}, pred={best.predicted_step_s*1000:.1f}ms, "
            f"score={best.score:.3f}, kv_reserve={reserve})"
        )
        self._last_eval_overhead_ms = (time.perf_counter() - t0) * 1000.0
        return self.token_budget

    def schedule(self, now: float) -> SchedulerOutput:
        out = super(AdaptiveScheduler, self).schedule(now)
        if out.items:
            pred, _, _, comp, mem = self._predict_batch(
                [(it.num_tokens, it.req.num_computed) for it in out.items]
            )
            self._last_pred = pred
            self._last_pred_step_s = pred
            self._last_pred_comp_s = comp
            self._last_pred_mem_s = mem
        return out

    def on_step_end(self, now, out, step_time, finished):
        self._recent_preemptions_ema += 0.1 * (float(len(out.preempted)) - self._recent_preemptions_ema)
        if self.use_feedback and self._last_pred:
            self.residual.update_online(step_time, self._last_pred, alpha=0.05)
        for r in finished:
            if hasattr(self.predictor, "update"):
                self.predictor.update(r.task, r.num_generated)
        return super(AdaptiveScheduler, self).on_step_end(now, out, step_time, finished)

    def stats(self) -> dict:
        return {
            "budget": self.token_budget,
            "mode": self.mode,
            "roofline_knee_tokens": self._last_knee_tokens,
            "kv_reserved_blocks": self._last_reserved_blocks,
            "slo_pressure": round(self._last_slo_pressure, 4),
            "predicted_step_s": self._last_pred_step_s,
            "predicted_compute_s": self._last_pred_comp_s,
            "predicted_memory_s": self._last_pred_mem_s,
            "eval_overhead_ms": round(self._last_eval_overhead_ms, 4),
            "residual_online_factor": round(self.residual.online_correction, 4),
            "candidates": self._last_candidates,
            "explanation": self._last_explanation,
        }
