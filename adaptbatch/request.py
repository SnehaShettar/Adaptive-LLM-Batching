"""Request life-cycle.

A request moves through:  WAITING -> RUNNING -> FINISHED
and can be pushed back RUNNING -> WAITING if it is *preempted* (its KV cache is
freed and later recomputed).

Token accounting (the single rule the whole engine relies on)
------------------------------------------------------------
* ``known_tokens  = prompt_len + num_generated``  (tokens whose ids we know)
* ``num_computed``  = tokens whose K/V are already in the KV cache
* ``pending       = known_tokens - num_computed``  (tokens still to run through the model)

A step that schedules ``n`` tokens for a request advances ``num_computed`` by ``n``.
When ``num_computed`` catches up with ``known_tokens`` the model has produced logits
for the last position, so one new token is sampled and ``num_generated`` grows by 1.

* prefill   : pending > 1 (the prompt, or prompt+generated after a preemption)
* decode    : pending == 1 (only the last sampled token needs to run)

This one rule covers normal prefill, chunked prefill, decode and recompute after
preemption without special cases.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class State(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    req_id: int
    arrival_time: float
    prompt_len: int
    output_len: int                 # true length; hidden from "fair" schedulers
    task: str = "chat"              # visible request type (chat / summarize / code)
    prompt_ids: Optional[List[int]] = None   # used only by the real GPU engine

    state: State = State.WAITING
    num_computed: int = 0
    num_generated: int = 0
    output_ids: List[int] = field(default_factory=list)

    first_scheduled_time: Optional[float] = None
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None
    token_times: List[float] = field(default_factory=list)
    num_preemptions: int = 0
    predicted_output_len: Optional[float] = None

    # ---- optional V2 live serving & semantic prediction metadata ------------
    prompt_text: Optional[str] = None
    correlation_id: Optional[str] = None
    priority: int = 0
    ttft_slo: Optional[float] = None
    tpot_slo: Optional[float] = None
    temperature: float = 0.0
    top_p: float = 1.0
    greedy: bool = True
    eos_token_id: Optional[int] = None
    eos_reached: bool = False
    cancelled: bool = False
    timed_out_live: bool = False
    predicted_q10: Optional[float] = None
    predicted_q50: Optional[float] = None
    predicted_q90: Optional[float] = None
    predicted_rank: Optional[float] = None
    predicted_uncertainty: Optional[float] = None
    predictor_version: Optional[str] = None
    stop_reason: Optional[str] = None

    # ---- token accounting -------------------------------------------------
    @property
    def known_tokens(self) -> int:
        return self.prompt_len + self.num_generated

    @property
    def pending(self) -> int:
        return self.known_tokens - self.num_computed

    @property
    def in_prefill(self) -> bool:
        return self.pending > 1

    @property
    def is_finished(self) -> bool:
        return (
            self.cancelled
            or self.timed_out_live
            or self.eos_reached
            or self.num_generated >= self.output_len
        )

    @property
    def context_len(self) -> int:
        """Tokens currently held in the KV cache."""
        return self.num_computed

    def all_token_ids(self) -> List[int]:
        return list(self.prompt_ids or []) + list(self.output_ids)

    # ---- transitions -------------------------------------------------------
    def advance(self, n_tokens: int) -> bool:
        """Mark n tokens as computed. Returns True if a new token must be sampled."""
        assert 0 < n_tokens <= self.pending, (n_tokens, self.pending)
        self.num_computed += n_tokens
        return self.num_computed == self.known_tokens

    def append_token(self, now: float, token_id: int = 0) -> None:
        self.num_generated += 1
        self.output_ids.append(token_id)
        self.token_times.append(now)
        if self.first_token_time is None:
            self.first_token_time = now

    def preempt(self) -> None:
        """Drop the KV cache; everything known must be recomputed later."""
        self.num_computed = 0
        self.num_preemptions += 1
        self.state = State.WAITING

    # ---- metrics -----------------------------------------------------------
    @property
    def ttft(self) -> Optional[float]:
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def e2e(self) -> Optional[float]:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def tpot(self) -> Optional[float]:
        """Mean time per output token after the first one."""
        if self.finish_time is None or self.first_token_time is None:
            return None
        if self.num_generated <= 1:
            return 0.0
        return (self.token_times[-1] - self.first_token_time) / (self.num_generated - 1)
