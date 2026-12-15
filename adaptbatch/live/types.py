"""Live serving types and execution-mode definitions."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class ExecutionMode(str, Enum):
    LIVE_INFERENCE = "live_inference"
    MEASURED_TRACE_REPLAY = "measured_trace_replay"
    DISCRETE_EVENT_SIMULATION = "discrete_event_simulation"


@dataclass
class LiveRequestSpec:
    prompt_text: str
    task: str = "chat"
    max_output_tokens: int = 64
    temperature: float = 0.0
    top_p: float = 1.0
    greedy: bool = True
    priority: int = 0
    ttft_slo: float = 2.0
    tpot_slo: float = 0.10
    timeout_s: float = 60.0
    correlation_id: Optional[str] = None
    model_id: Optional[str] = None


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


@dataclass
class SchedulingDecision:
    iteration: int
    timestamp: float
    execution_mode: str
    policy: str
    controller_mode: str
    selected_budget: int
    prefill_tokens: int
    decode_tokens: int
    active_seqs: int
    waiting_seqs: int
    predicted_compute_s: float
    predicted_memory_s: float
    predicted_step_s: float
    measured_step_s: float
    roofline_knee_tokens: int
    kv_util: float
    kv_allocated_blocks: int
    kv_reserved_blocks: int
    kv_total_blocks: int
    slo_pressure: float
    selected_req_ids: List[int] = field(default_factory=list)
    rejected_req_ids: List[int] = field(default_factory=list)
    preempted_req_ids: List[int] = field(default_factory=list)
    candidates: List[Dict[str, Any]] = field(default_factory=list)
    explanation: str = ""
