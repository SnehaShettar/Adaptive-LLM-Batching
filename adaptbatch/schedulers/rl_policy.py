"""Experimental bounded Reinforcement Learning (RL) scheduler extension.

Evaluates a simulation-trained linear/Q-table policy over bounded budget multipliers
on top of HARP-Batch's safety constraints. Must be treated strictly as an optional
research extension — never bypasses KV hard constraints or deterministic fallback.
"""
from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from .base import ScheduledItem
from .harp import HARPBatchScheduler


BOUNDED_ACTIONS: Tuple[Tuple[float, float], ...] = (
    (0.5, 1.0),   # conservative budget, normal reserve
    (0.75, 1.25), # tighten budget, raise KV reserve
    (1.0, 1.0),   # nominal HARP knee
    (1.25, 0.9),  # boost prefill, slight reserve relax
    (1.6, 0.8),   # aggressive TTFT catch-up
)


class BoundedRLScheduler(HARPBatchScheduler):
    """Experimental bounded-action RL scheduler (`rl`)."""

    name = "rl"

    def __init__(self, kv, *, policy_weights: Optional[np.ndarray] = None, epsilon: float = 0.0, **kw):
        super().__init__(kv, **kw)
        # Default weights initialized conservatively toward nominal/catch-up balance;
        # can be trained in simulation via `train_in_simulator`.
        if policy_weights is None:
            # shape: (len(BOUNDED_ACTIONS), 5) over [queue_norm, kv_util, slo_pressure, active_norm, step_ratio]
            self.policy_weights = np.array([
                [-0.2,  1.2, -0.8,  0.3,  0.8],
                [ 0.1,  1.6, -0.5,  0.5,  0.6],
                [ 0.3,  0.2,  0.1,  0.2,  0.0],
                [ 0.8, -0.6,  1.1, -0.2, -0.4],
                [ 1.1, -1.2,  1.8, -0.4, -0.8],
            ], dtype=np.float64)
        else:
            self.policy_weights = np.asarray(policy_weights, dtype=np.float64)
        self.epsilon = epsilon
        self._rng = np.random.default_rng(42)
        self._last_action_idx = 2

    def _observe(self, now: float, decodes: List[ScheduledItem]) -> np.ndarray:
        q_norm = min(2.0, len(self.waiting) / 16.0)
        kv_u = self.kv.utilization
        pressure = 0.0
        if self.waiting:
            pressure = min(2.0, max(0.0, (now - min(r.arrival_time for r in self.waiting)) / max(self.ttft_slo, 1e-3)))
        act_norm = min(2.0, len(self.running) / 32.0)
        step_ratio = min(2.0, self.step_ema / max(self.tpot_slo, 1e-3))
        return np.array([q_norm, kv_u, pressure, act_norm, step_ratio], dtype=np.float64)

    def _current_budget(self, now: float, decodes: List[ScheduledItem]) -> int:
        base_budget = super()._current_budget(now, decodes)
        obs = self._observe(now, decodes)
        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            act_idx = int(self._rng.integers(0, len(BOUNDED_ACTIONS)))
        else:
            q_vals = self.policy_weights @ obs
            act_idx = int(np.argmax(q_vals))
        self._last_action_idx = act_idx
        bud_mult, res_mult = BOUNDED_ACTIONS[act_idx]
        self.risk_kv.base_reserve_frac = float(np.clip(0.08 * res_mult, 0.02, 0.25))
        adj_prefill = max(0, int((base_budget - len(decodes)) * bud_mult))
        self.token_budget = int(min(self.max_budget, max(self.min_budget, len(decodes) + adj_prefill)))
        self.mode = f"rl_act_{act_idx}"
        self._last_explanation = (
            f"RL[bounded act={act_idx}, mult={bud_mult:.2f}] -> budget={self.token_budget}"
        )
        return self.token_budget
