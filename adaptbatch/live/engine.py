"""Real-time wall-clock asynchronous LLM serving engine."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
import threading
import time
from typing import Any, AsyncIterator, Deque, Dict, List, Optional, Tuple
import uuid

from ..cost_model import CostModel
from ..kv_cache import BlockManager
from ..request import Request, State
from ..schedulers import make_scheduler
from ..schedulers.base import Scheduler, SchedulerOutput
from .events import EventBus
from .model_adapters import ModelAdapter, build_model_adapter
from .types import ExecutionMode, LiveRequestSpec, SchedulingDecision


class BackpressureError(RuntimeError):
    """Raised when the live waiting queue exceeds configured capacity."""


class ContextLengthError(ValueError):
    """Raised when prompt + requested output exceeds the loaded model context."""


@dataclass
class TokenChunk:
    req_id: int
    token_id: int
    delta_text: str
    full_text: str
    num_generated: int
    finished: bool
    stop_reason: Optional[str] = None
    timestamp: float = 0.0


@dataclass
class LiveRequestRecord:
    req_id: int
    correlation_id: str
    prompt_text: str
    task: str
    priority: int
    max_output_tokens: int
    ttft_slo: float
    tpot_slo: float
    timeout_s: float
    request: Request
    generated_text: str = ""
    error: Optional[str] = None
    created_at_wall: float = 0.0
    queue: Optional[asyncio.Queue] = field(default=None, repr=False)
    done_event: Optional[asyncio.Event] = field(default=None, repr=False)
    loop: Optional[asyncio.AbstractEventLoop] = field(default=None, repr=False)

    def to_summary(self) -> Dict[str, Any]:
        r = self.request
        return {
            "req_id": self.req_id,
            "correlation_id": self.correlation_id,
            "task": self.task,
            "priority": self.priority,
            "state": r.state.value,
            "prompt_text": self.prompt_text[:240],
            "prompt_len": r.prompt_len,
            "max_output_tokens": self.max_output_tokens,
            "num_computed": r.num_computed,
            "num_generated": r.num_generated,
            "generated_text": self.generated_text,
            "predicted_output_len": r.predicted_output_len,
            "predicted_q10": r.predicted_q10,
            "predicted_q50": r.predicted_q50,
            "predicted_q90": r.predicted_q90,
            "predicted_rank": r.predicted_rank,
            "predicted_uncertainty": r.predicted_uncertainty,
            "predictor_version": r.predictor_version,
            "num_preemptions": r.num_preemptions,
            "ttft_s": r.ttft,
            "tpot_s": r.tpot,
            "e2e_s": r.e2e,
            "ttft_slo": self.ttft_slo,
            "tpot_slo": self.tpot_slo,
            "stop_reason": r.stop_reason,
            "cancelled": r.cancelled,
            "timed_out": r.timed_out_live,
            "arrival_time": r.arrival_time,
            "first_token_time": r.first_token_time,
            "finish_time": r.finish_time,
            "error": self.error,
        }


class LiveServingEngine:
    """Wall-clock asynchronous serving loop wrapping `adaptbatch` schedulers & adapters."""

    def __init__(
        self,
        *,
        model_id: str = "tiny-random",
        scheduler_name: str = "harp",
        num_blocks: int = 256,
        block_size: int = 16,
        max_waiting_requests: int = 128,
        ttft_slo: float = 2.0,
        tpot_slo: float = 0.10,
        device: str = "auto",
        backend: str = "auto",
        event_bus: Optional[EventBus] = None,
        predictor: Optional[Any] = None,
        residual_model: Optional[Any] = None,
        local_files_only: bool = False,
    ):
        self.execution_mode = ExecutionMode.LIVE_INFERENCE.value
        self.event_bus = event_bus or EventBus()
        self.model_id = model_id
        self.scheduler_name = scheduler_name
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_waiting_requests = max_waiting_requests
        self.ttft_slo = ttft_slo
        self.tpot_slo = tpot_slo
        self.device_req = device
        self.backend_req = backend
        self.local_files_only = local_files_only

        self._lock = threading.RLock()
        self.kv = BlockManager(num_blocks=num_blocks, block_size=block_size)
        self.adapter: ModelAdapter = build_model_adapter(
            model_id=model_id,
            kv=self.kv,
            device=device,
            backend=backend,
            local_files_only=local_files_only,
        )
        self.cost_model = self._build_cost_model()
        self.predictor = predictor
        self.residual_model = residual_model
        self.scheduler: Scheduler = self._build_scheduler(scheduler_name)

        self._next_req_id = 1
        self._records: Dict[int, LiveRequestRecord] = {}
        self._pending_inbox: Deque[LiveRequestRecord] = deque()
        self._cancel_ids: set[int] = set()
        self._decisions: Deque[SchedulingDecision] = deque(maxlen=500)
        self._step_latencies: Deque[Tuple[float, float]] = deque(maxlen=1000)
        self._recent_itl: Deque[float] = deque(maxlen=2000)

        self._iteration = 0
        self._total_generated_tokens = 0
        self._total_completed = 0
        self._total_failed = 0
        self._total_cancelled = 0
        self._start_wall = time.monotonic()

        self._running = False
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None

    def _build_cost_model(self) -> CostModel:
        from ..cost_model import GPUSpec
        dev = self.adapter.device
        if dev == "cuda":
            gpu = GPUSpec(name="CUDA GPU", peak_flops=65e12, mem_bw=300e9, mem_bytes=16e9, mfu=0.45, bw_eff=0.75)
        elif dev == "mps":
            gpu = GPUSpec(name="Apple Silicon MPS", peak_flops=4e12, mem_bw=100e9, mem_bytes=8e9, mfu=0.35, bw_eff=0.65)
        else:
            gpu = GPUSpec(name="CPU", peak_flops=0.4e12, mem_bw=50e9, mem_bytes=8e9, mfu=0.25, bw_eff=0.5, step_overhead=0.002)
        return CostModel(gpu=gpu, model=self.adapter.model_spec)

    def _build_scheduler(self, name: str, **extra_kw) -> Scheduler:
        kw: Dict[str, Any] = dict(extra_kw)
        if name in ("static", "dynamic"):
            kw.setdefault("max_new_tokens", min(256, self.adapter.max_context_len // 2))
            if name == "static":
                kw.setdefault("batch_size", 4)
                kw.setdefault("max_wait", 0.25)
        elif name in ("adaptive", "harp", "rl"):
            kw.setdefault("cost_model", self.cost_model)
            kw.setdefault("ttft_slo", self.ttft_slo)
            kw.setdefault("tpot_slo", self.tpot_slo)
            if self.predictor is not None:
                kw.setdefault("predictor", self.predictor)
            if name in ("harp", "rl") and self.residual_model is not None:
                kw.setdefault("residual_model", self.residual_model)
        return make_scheduler(name, self.kv, **kw)

    # ---- Lifecycle --------------------------------------------------------
    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._serving_loop,
                name="adaptbatch-live-worker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            self._wake_event.set()
            th = self._worker_thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_s)

    def reconfigure(
        self,
        *,
        scheduler_name: Optional[str] = None,
        model_id: Optional[str] = None,
        num_blocks: Optional[int] = None,
        ttft_slo: Optional[float] = None,
        tpot_slo: Optional[float] = None,
        predictor: Optional[Any] = None,
        residual_model: Optional[Any] = None,
        scheduler_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Safely reconfigure engine policy, SLOs, predictors, or model when drained."""
        was_running = self._running
        if was_running:
            self.stop(timeout_s=5.0)
        try:
            with self._lock:
                if ttft_slo is not None:
                    self.ttft_slo = float(ttft_slo)
                if tpot_slo is not None:
                    self.tpot_slo = float(tpot_slo)
                if predictor is not None:
                    self.predictor = predictor
                if residual_model is not None:
                    self.residual_model = residual_model

                reload_model = (
                    (model_id is not None and model_id != self.model_id)
                    or (num_blocks is not None and num_blocks != self.num_blocks)
                )
                if num_blocks is not None:
                    self.num_blocks = int(num_blocks)
                if reload_model:
                    if model_id is not None:
                        self.model_id = model_id
                    self.kv = BlockManager(num_blocks=self.num_blocks, block_size=self.block_size)
                    self.adapter = build_model_adapter(
                        model_id=self.model_id,
                        kv=self.kv,
                        device=self.device_req,
                        backend=self.backend_req,
                        local_files_only=self.local_files_only,
                    )
                    self.cost_model = self._build_cost_model()
                else:
                    # Reset KV for clean policy swap
                    self.kv = BlockManager(num_blocks=self.num_blocks, block_size=self.block_size)
                    self.adapter.kv = self.kv
                    if hasattr(self.adapter, "executor"):
                        self.adapter.executor.kv = self.kv

                if scheduler_name is not None:
                    self.scheduler_name = scheduler_name
                self.scheduler = self._build_scheduler(
                    self.scheduler_name, **(scheduler_kwargs or {})
                )
                self._pending_inbox.clear()
        finally:
            if was_running:
                self.start()
        return self.status()

    # ---- Submission & Streaming ------------------------------------------
    def submit(
        self,
        spec: LiveRequestSpec,
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> LiveRequestRecord:
        if not self._running:
            self.start()

        corr_id = spec.correlation_id or uuid.uuid4().hex[:12]
        with self._lock:
            queued_count = len(self._pending_inbox) + len(self.scheduler.waiting)
            if queued_count >= self.max_waiting_requests:
                self.event_bus.emit(
                    "REQUEST_FAILED",
                    service="gateway",
                    execution_mode=self.execution_mode,
                    level="WARN",
                    correlation_id=corr_id,
                    message=f"Backpressure: waiting queue full ({queued_count}/{self.max_waiting_requests})",
                )
                raise BackpressureError(
                    f"Queue capacity exceeded ({queued_count}/{self.max_waiting_requests})"
                )
            req_id = self._next_req_id
            self._next_req_id += 1

        self.event_bus.emit(
            "REQUEST_RECEIVED",
            service="gateway",
            execution_mode=self.execution_mode,
            req_id=req_id,
            correlation_id=corr_id,
            message=f"Received {spec.task} prompt ({len(spec.prompt_text)} chars)",
            payload={"task": spec.task, "max_output_tokens": spec.max_output_tokens},
        )

        prompt_ids = self.adapter.tokenize(spec.prompt_text)
        prompt_len = len(prompt_ids)
        max_out = max(1, int(spec.max_output_tokens))
        if prompt_len + max_out > self.adapter.max_context_len:
            msg = (
                f"prompt_len ({prompt_len}) + max_output_tokens ({max_out}) "
                f"exceeds context limit ({self.adapter.max_context_len})"
            )
            self.event_bus.emit(
                "REQUEST_FAILED",
                service="worker",
                execution_mode=self.execution_mode,
                level="ERROR",
                req_id=req_id,
                correlation_id=corr_id,
                message=msg,
            )
            raise ContextLengthError(msg)

        self.event_bus.emit(
            "PROMPT_TOKENIZED",
            service="worker",
            execution_mode=self.execution_mode,
            req_id=req_id,
            correlation_id=corr_id,
            message=f"Tokenized into {prompt_len} tokens",
            payload={"prompt_len": prompt_len, "model_id": self.model_id},
        )

        now = time.monotonic() - self._start_wall
        req = Request(
            req_id=req_id,
            arrival_time=now,
            prompt_len=prompt_len,
            output_len=max_out,
            task=spec.task,
            prompt_ids=prompt_ids,
            prompt_text=spec.prompt_text,
            correlation_id=corr_id,
            priority=spec.priority,
            ttft_slo=spec.ttft_slo,
            tpot_slo=spec.tpot_slo,
            temperature=spec.temperature,
            top_p=spec.top_p,
            greedy=spec.greedy,
            eos_token_id=self.adapter.eos_token_id,
        )

        # Output-length prediction (advanced interface or fallback EMA)
        self._apply_prediction(req, spec)

        q = asyncio.Queue(maxsize=max_out + 16) if loop is not None else None
        done_ev = asyncio.Event() if loop is not None else None
        rec = LiveRequestRecord(
            req_id=req_id,
            correlation_id=corr_id,
            prompt_text=spec.prompt_text,
            task=spec.task,
            priority=spec.priority,
            max_output_tokens=max_out,
            ttft_slo=spec.ttft_slo,
            tpot_slo=spec.tpot_slo,
            timeout_s=spec.timeout_s,
            request=req,
            created_at_wall=time.time(),
            queue=q,
            done_event=done_ev,
            loop=loop,
        )

        with self._lock:
            self._records[req_id] = rec
            self._pending_inbox.append(rec)
        self._wake_event.set()
        return rec

    def _apply_prediction(self, req: Request, spec: LiveRequestSpec) -> None:
        pred_val = 64.0
        q10, q50, q90 = 32.0, 64.0, 128.0
        rank_score = 64.0
        uncertainty = 0.5
        version = "ema-v1-fallback"

        pred_obj = self.predictor or getattr(self.scheduler, "predictor", None)
        if pred_obj is not None:
            if hasattr(pred_obj, "predict_rich"):
                res = pred_obj.predict_rich(
                    prompt_text=spec.prompt_text,
                    prompt_len=req.prompt_len,
                    task=spec.task,
                    model_id=self.model_id,
                    max_output_tokens=spec.max_output_tokens,
                )
                pred_val = res.expected_len
                q10, q50, q90 = res.q10, res.q50, res.q90
                rank_score = res.rank_score
                uncertainty = res.uncertainty
                version = res.predictor_version
            elif hasattr(pred_obj, "predict"):
                pred_val = float(pred_obj.predict(spec.task))
                q50 = pred_val
                q10 = max(4.0, 0.5 * q50)
                q90 = min(float(spec.max_output_tokens), 1.8 * q50)
                rank_score = pred_val

        req.predicted_output_len = min(float(spec.max_output_tokens), max(1.0, pred_val))
        req.predicted_q10 = q10
        req.predicted_q50 = q50
        req.predicted_q90 = q90
        req.predicted_rank = rank_score
        req.predicted_uncertainty = uncertainty
        req.predictor_version = version

        self.event_bus.emit(
            "OUTPUT_LENGTH_PREDICTED",
            service="worker",
            execution_mode=self.execution_mode,
            req_id=req.req_id,
            correlation_id=req.correlation_id,
            message=(
                f"Predicted output={req.predicted_output_len:.1f} tok "
                f"[q10={q10:.0f}, q50={q50:.0f}, q90={q90:.0f}] via {version}"
            ),
            payload={
                "expected": req.predicted_output_len,
                "q10": q10,
                "q50": q50,
                "q90": q90,
                "rank_score": rank_score,
                "uncertainty": uncertainty,
                "predictor_version": version,
            },
        )

    def cancel(self, req_id: int) -> bool:
        with self._lock:
            rec = self._records.get(req_id)
            if rec is None or rec.request.finish_time is not None:
                return False
            self._cancel_ids.add(req_id)
        self._wake_event.set()
        return True

    async def stream_tokens(self, req_id: int) -> AsyncIterator[TokenChunk]:
        rec = self._records.get(req_id)
        if rec is None or rec.queue is None:
            return
        while True:
            chunk: TokenChunk = await rec.queue.get()
            yield chunk
            if chunk.finished:
                break

    # ---- Worker Loop ------------------------------------------------------
    def _serving_loop(self) -> None:
        while not self._stop_event.is_set():
            did_work = self._run_one_iteration()
            if not did_work:
                self._wake_event.wait(timeout=0.02)
                self._wake_event.clear()

    def _run_one_iteration(self) -> bool:
        with self._lock:
            now = time.monotonic() - self._start_wall

            # 1) Admit newly submitted requests into scheduler waiting queue
            while self._pending_inbox:
                rec = self._pending_inbox.popleft()
                self.scheduler.add_request(rec.request, now)
                self.event_bus.emit(
                    "REQUEST_QUEUED",
                    service="worker",
                    execution_mode=self.execution_mode,
                    req_id=rec.req_id,
                    correlation_id=rec.correlation_id,
                    message=f"Queued req {rec.req_id} (waiting={len(self.scheduler.waiting)})",
                    payload={"waiting": len(self.scheduler.waiting)},
                )

            # 2) Handle cancellations & timeouts
            self._process_cancellations_and_timeouts(now)

            if not self.scheduler.has_unfinished():
                return False

            self._iteration += 1
            it_id = self._iteration
            self.scheduler.draining = False

            self.event_bus.emit(
                "SCHEDULING_ITERATION_STARTED",
                service="scheduler",
                execution_mode=self.execution_mode,
                iteration=it_id,
                message=f"Iter #{it_id}: waiting={len(self.scheduler.waiting)}, running={len(self.scheduler.running)}",
                payload={"waiting": len(self.scheduler.waiting), "running": len(self.scheduler.running)},
            )

            out = self.scheduler.schedule(now)
            stats = self.scheduler.stats()

            if "candidates" in stats and stats["candidates"]:
                self.event_bus.emit(
                    "CANDIDATE_BUDGETS_EVALUATED",
                    service="scheduler",
                    execution_mode=self.execution_mode,
                    iteration=it_id,
                    message=f"Evaluated {len(stats['candidates'])} budget candidates; chosen={stats.get('budget')}",
                    payload={"candidates": stats["candidates"][:6], "selected_budget": stats.get("budget")},
                )

            self.event_bus.emit(
                "KV_CACHE_CAPACITY_CHECKED",
                service="scheduler",
                execution_mode=self.execution_mode,
                iteration=it_id,
                message=(
                    f"KV blocks: used={self.kv.num_used}/{self.kv.num_blocks}, "
                    f"reserved={stats.get('kv_reserved_blocks', 0)}, free={self.kv.num_free}"
                ),
                payload={
                    "used": self.kv.num_used,
                    "free": self.kv.num_free,
                    "total": self.kv.num_blocks,
                    "reserved": stats.get("kv_reserved_blocks", 0),
                    "utilization": round(self.kv.utilization, 4),
                },
            )

            for pr in out.preempted:
                self.adapter.release(pr)
                self.event_bus.emit(
                    "PREEMPTION_TRIGGERED",
                    service="scheduler",
                    execution_mode=self.execution_mode,
                    level="WARN",
                    req_id=pr.req_id,
                    iteration=it_id,
                    message=f"Preempted req {pr.req_id} (count={pr.num_preemptions})",
                    payload={"num_preemptions": pr.num_preemptions},
                )

            if out.empty:
                return False

            selected_ids = [it.req.req_id for it in out.items]
            rejected_ids = [r.req_id for r in self.scheduler.waiting]
            self.event_bus.emit(
                "BATCH_SELECTED",
                service="scheduler",
                execution_mode=self.execution_mode,
                iteration=it_id,
                message=(
                    f"Batch: {len(out.items)} seqs, {out.num_prefill_tokens} prefill + "
                    f"{out.num_decode} decode tok (budget={stats.get('budget', out.num_tokens)})"
                ),
                payload={
                    "selected_req_ids": selected_ids,
                    "rejected_req_ids": rejected_ids,
                    "prefill_tokens": out.num_prefill_tokens,
                    "decode_tokens": out.num_decode,
                    "total_tokens": out.num_tokens,
                    "explanation": stats.get("explanation", ""),
                },
            )

        # Execute outside lock? No, model/cache are single-GPU sequential anyway; keep lock or release after.
        # Holding lock only for scheduling/state while letting status readers read snapshots safely:
        # Actually, let's execute under lock or copy needed refs? Running execute_step under a separate exec_lock
        # allows GET /status /events /kv to never block during slow model forward passes!
        step_dur, sampled = self.adapter.execute_step(out)

        with self._lock:
            now = time.monotonic() - self._start_wall
            if out.num_prefill_tokens > 0:
                self.event_bus.emit(
                    "PREFILL_EXECUTED",
                    service="executor",
                    execution_mode=self.execution_mode,
                    iteration=it_id,
                    message=f"Executed {out.num_prefill_tokens} prefill tokens in {step_dur*1000:.2f} ms",
                    payload={"prefill_tokens": out.num_prefill_tokens, "dur_ms": round(step_dur * 1000, 3)},
                )
            if out.num_decode > 0:
                self.event_bus.emit(
                    "DECODE_EXECUTED",
                    service="executor",
                    execution_mode=self.execution_mode,
                    iteration=it_id,
                    message=f"Executed {out.num_decode} decode tokens in {step_dur*1000:.2f} ms",
                    payload={"decode_tokens": out.num_decode, "dur_ms": round(step_dur * 1000, 3)},
                )

            finished: List[Request] = []
            for it in out.items:
                r = it.req
                if r.advance(it.num_tokens):
                    tok_id = sampled.get(r.req_id, 0)
                    r.append_token(now, tok_id)
                    if len(r.token_times) > 1:
                        self._recent_itl.append(r.token_times[-1] - r.token_times[-2])
                    self._total_generated_tokens += 1

                    if r.eos_token_id is not None and tok_id == r.eos_token_id:
                        r.eos_reached = True
                        r.stop_reason = "eos"
                    elif r.num_generated >= r.output_len:
                        r.stop_reason = "max_tokens"

                    rec = self._records.get(r.req_id)
                    if rec is not None:
                        full_text = self.adapter.decode_tokens(r.output_ids)
                        delta = full_text[len(rec.generated_text):]
                        rec.generated_text = full_text
                        self.event_bus.emit(
                            "TOKEN_GENERATED",
                            service="executor",
                            execution_mode=self.execution_mode,
                            req_id=r.req_id,
                            correlation_id=r.correlation_id,
                            iteration=it_id,
                            message=f"req {r.req_id} token #{r.num_generated}: {delta!r}",
                            payload={"token_id": tok_id, "num_generated": r.num_generated, "delta": delta},
                        )
                        self._push_chunk(
                            rec,
                            TokenChunk(
                                req_id=r.req_id,
                                token_id=tok_id,
                                delta_text=delta,
                                full_text=full_text,
                                num_generated=r.num_generated,
                                finished=r.is_finished,
                                stop_reason=r.stop_reason,
                                timestamp=time.time(),
                            ),
                        )

                    if r.is_finished:
                        finished.append(r)

            completed = self.scheduler.on_step_end(now, out, step_dur, finished)
            for r in completed:
                self.adapter.release(r)
                self._total_completed += 1
                rec = self._records.get(r.req_id)
                if rec is not None and rec.done_event is not None and rec.loop is not None:
                    try:
                        rec.loop.call_soon_threadsafe(rec.done_event.set)
                    except Exception:
                        pass
                self.event_bus.emit(
                    "REQUEST_COMPLETED",
                    service="worker",
                    execution_mode=self.execution_mode,
                    req_id=r.req_id,
                    correlation_id=r.correlation_id,
                    iteration=it_id,
                    message=(
                        f"Completed req {r.req_id}: {r.num_generated} tok, "
                        f"TTFT={(r.ttft or 0)*1000:.1f}ms, TPOT={(r.tpot or 0)*1000:.1f}ms, reason={r.stop_reason}"
                    ),
                    payload={
                        "num_generated": r.num_generated,
                        "ttft_s": r.ttft,
                        "tpot_s": r.tpot,
                        "e2e_s": r.e2e,
                        "stop_reason": r.stop_reason,
                    },
                )

            post_stats = self.scheduler.stats()
            pred_step_s = float(post_stats.get("predicted_step_s", 0.0) or 0.0)
            if pred_step_s <= 0:
                pred_step_s = self.cost_model.step_time([(it.num_tokens, it.req.num_computed) for it in out.items])
            _, pred_comp_s, pred_mem_s = self.cost_model.breakdown(
                [(it.num_tokens, max(0, it.req.num_computed - it.num_tokens)) for it in out.items]
            )

            self._step_latencies.append((time.time(), step_dur))
            self.event_bus.emit(
                "STEP_LATENCY_MEASURED",
                service="telemetry",
                execution_mode=self.execution_mode,
                iteration=it_id,
                message=f"Step #{it_id}: measured={step_dur*1000:.2f}ms, pred={pred_step_s*1000:.2f}ms",
                payload={"measured_s": step_dur, "predicted_s": pred_step_s},
            )
            self.event_bus.emit(
                "CONTROLLER_UPDATED",
                service="scheduler",
                execution_mode=self.execution_mode,
                iteration=it_id,
                message=(
                    f"Controller mode={post_stats.get('mode', self.scheduler_name)} "
                    f"budget={post_stats.get('budget', out.num_tokens)} kv={self.kv.utilization:.1%}"
                ),
                payload=post_stats,
            )

            decision = SchedulingDecision(
                iteration=it_id,
                timestamp=time.time(),
                execution_mode=self.execution_mode,
                policy=self.scheduler_name,
                controller_mode=str(post_stats.get("mode", self.scheduler_name)),
                selected_budget=int(post_stats.get("budget", out.num_tokens) or out.num_tokens),
                prefill_tokens=out.num_prefill_tokens,
                decode_tokens=out.num_decode,
                active_seqs=len(self.scheduler.running),
                waiting_seqs=len(self.scheduler.waiting),
                predicted_compute_s=float(post_stats.get("predicted_compute_s", pred_comp_s)),
                predicted_memory_s=float(post_stats.get("predicted_memory_s", pred_mem_s)),
                predicted_step_s=pred_step_s,
                measured_step_s=step_dur,
                roofline_knee_tokens=int(post_stats.get("roofline_knee_tokens", 0)),
                kv_util=self.kv.utilization,
                kv_allocated_blocks=self.kv.num_used,
                kv_reserved_blocks=int(post_stats.get("kv_reserved_blocks", 0)),
                kv_total_blocks=self.kv.num_blocks,
                slo_pressure=float(post_stats.get("slo_pressure", 0.0)),
                selected_req_ids=selected_ids,
                rejected_req_ids=rejected_ids,
                preempted_req_ids=[r.req_id for r in out.preempted],
                candidates=list(post_stats.get("candidates", [])),
                explanation=str(post_stats.get("explanation", f"{self.scheduler_name} selected {len(out.items)} items")),
            )
            self._decisions.append(decision)
            return True

    def _process_cancellations_and_timeouts(self, now: float) -> None:
        to_remove: List[Tuple[Request, str]] = []
        for r in list(self.scheduler.waiting) + list(self.scheduler.running):
            rec = self._records.get(r.req_id)
            if r.req_id in self._cancel_ids:
                to_remove.append((r, "cancelled"))
                self._cancel_ids.discard(r.req_id)
            elif rec and (now - r.arrival_time) > rec.timeout_s:
                to_remove.append((r, "timeout"))

        for r, reason in to_remove:
            if r in self.scheduler.waiting:
                self.scheduler.waiting.remove(r)
            if r in self.scheduler.running:
                self.scheduler.running.remove(r)
            self.kv.free(r.req_id)
            self.adapter.release(r)
            r.state = State.FINISHED
            r.finish_time = now
            r.stop_reason = reason
            if reason == "cancelled":
                r.cancelled = True
                self._total_cancelled += 1
            else:
                r.timed_out_live = True
                self._total_failed += 1
            rec = self._records.get(r.req_id)
            if rec is not None:
                self._push_chunk(
                    rec,
                    TokenChunk(
                        req_id=r.req_id,
                        token_id=-1,
                        delta_text="",
                        full_text=rec.generated_text,
                        num_generated=r.num_generated,
                        finished=True,
                        stop_reason=reason,
                        timestamp=time.time(),
                    ),
                )
                if rec.done_event is not None and rec.loop is not None:
                    try:
                        rec.loop.call_soon_threadsafe(rec.done_event.set)
                    except Exception:
                        pass
            self.event_bus.emit(
                "REQUEST_CANCELLED" if reason == "cancelled" else "REQUEST_FAILED",
                service="worker",
                execution_mode=self.execution_mode,
                level="WARN",
                req_id=r.req_id,
                correlation_id=r.correlation_id,
                message=f"Request {r.req_id} stopped ({reason})",
            )

    @staticmethod
    def _push_chunk(rec: LiveRequestRecord, chunk: TokenChunk) -> None:
        if rec.queue is None or rec.loop is None or rec.loop.is_closed():
            return
        try:
            rec.loop.call_soon_threadsafe(rec.queue.put_nowait, chunk)
        except Exception:
            pass

    # ---- Telemetry & State Inspection -------------------------------------
    def status(self) -> Dict[str, Any]:
        with self._lock:
            done_recs = [r for r in self._records.values() if r.request.finish_time is not None]
            ttfts = [r.request.ttft for r in done_recs if r.request.ttft is not None]
            tpots = [r.request.tpot for r in done_recs if r.request.tpot is not None]
            itls = list(self._recent_itl)
            slo_ok = sum(
                1
                for r in done_recs
                if not r.request.cancelled
                and not r.request.timed_out_live
                and (r.request.ttft or 999) <= r.ttft_slo
                and (r.request.tpot or 0.0) <= r.tpot_slo
            )
            elapsed = max(time.monotonic() - self._start_wall, 1e-6)

            def _pct(vals, q):
                if not vals:
                    return 0.0
                s = sorted(vals)
                idx = min(len(s) - 1, int(round((q / 100.0) * (len(s) - 1))))
                return float(s[idx])

            pred_obj = self.predictor or getattr(self.scheduler, "predictor", None)
            predictor_name = getattr(pred_obj, "version", "ema-v1-fallback")
            fallback_active = predictor_name.startswith("ema") or self.residual_model is None
            last_dec = asdict(self._decisions[-1]) if self._decisions else None

            return {
                "execution_mode": self.execution_mode,
                "running": self._running,
                "scheduler": self.scheduler_name,
                "model_id": self.model_id,
                "backend": self.adapter.backend_name,
                "device": self.adapter.device,
                "dtype": self.adapter.dtype_name,
                "supports_iteration_control": self.adapter.supports_iteration_control,
                "capabilities": self.adapter.capabilities,
                "predictor": predictor_name,
                "fallback_active": fallback_active,
                "iteration": self._iteration,
                "active_requests": len(self.scheduler.running),
                "waiting_requests": len(self.scheduler.waiting) + len(self._pending_inbox),
                "completed_requests": self._total_completed,
                "cancelled_requests": self._total_cancelled,
                "failed_requests": self._total_failed,
                "total_generated_tokens": self._total_generated_tokens,
                "output_tokens_per_s": round(self._total_generated_tokens / elapsed, 2),
                "requests_per_s": round(self._total_completed / elapsed, 3),
                "slo_attainment": round(slo_ok / len(done_recs), 4) if done_recs else 1.0,
                "slo_goodput_req_s": round(slo_ok / elapsed, 3),
                "ttft_p99_ms": round(_pct(ttfts, 99) * 1000, 2),
                "tpot_p99_ms": round(_pct(tpots, 99) * 1000, 2),
                "itl_p99_ms": round(_pct(itls, 99) * 1000, 2),
                "kv_used_blocks": self.kv.num_used,
                "kv_free_blocks": self.kv.num_free,
                "kv_total_blocks": self.kv.num_blocks,
                "kv_block_size": self.kv.block_size,
                "kv_utilization": round(self.kv.utilization, 4),
                "total_preemptions": self.scheduler.total_preemptions,
                "ttft_slo": self.ttft_slo,
                "tpot_slo": self.tpot_slo,
                "latest_decision": last_dec,
            }

    def queue_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = time.monotonic() - self._start_wall
            def _fmt(r: Request):
                rec = self._records.get(r.req_id)
                wait_s = max(0.0, now - r.arrival_time)
                return {
                    "req_id": r.req_id,
                    "correlation_id": r.correlation_id,
                    "task": r.task,
                    "state": r.state.value,
                    "priority": r.priority,
                    "prompt_len": r.prompt_len,
                    "num_computed": r.num_computed,
                    "num_generated": r.num_generated,
                    "pending": r.pending,
                    "max_output_tokens": r.output_len,
                    "predicted_output_len": r.predicted_output_len,
                    "predicted_q10": r.predicted_q10,
                    "predicted_q50": r.predicted_q50,
                    "predicted_q90": r.predicted_q90,
                    "predicted_rank": r.predicted_rank,
                    "wait_time_s": round(wait_s, 3),
                    "aging_boost": round(2.0 * wait_s, 3),
                    "remaining_work_est": round(max(1.0, (r.predicted_output_len or 64.0) - r.num_generated), 1),
                    "blocks_held": self.kv.blocks_held(r.req_id),
                    "num_preemptions": r.num_preemptions,
                    "prompt_preview": (rec.prompt_text[:100] if rec else ""),
                }

            return {
                "timestamp": time.time(),
                "iteration": self._iteration,
                "scheduler": self.scheduler_name,
                "waiting": [_fmt(r) for r in self.scheduler.waiting],
                "running": [_fmt(r) for r in self.scheduler.running],
                "recent_completed": [
                    rec.to_summary()
                    for rec in sorted(
                        (r for r in self._records.values() if r.request.finish_time is not None),
                        key=lambda x: x.req_id,
                        reverse=True,
                    )[:25]
                ],
                "decisions": [asdict(d) for d in list(self._decisions)[-50:]],
            }

    def kv_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            block_owners: List[Optional[int]] = [None] * self.kv.num_blocks
            tables: Dict[str, List[int]] = {}
            for req_id, tbl in self.kv.tables.items():
                tables[str(req_id)] = list(tbl)
                for b in tbl:
                    if 0 <= b < self.kv.num_blocks:
                        block_owners[b] = req_id
            last_dec = self._decisions[-1] if self._decisions else None
            return {
                "note": "Logical KV block allocation managed by BlockManager (distinct from raw GPU/process RSS memory).",
                "num_blocks": self.kv.num_blocks,
                "block_size": self.kv.block_size,
                "num_used": self.kv.num_used,
                "num_free": self.kv.num_free,
                "reserved_blocks": last_dec.kv_reserved_blocks if last_dec else 0,
                "utilization": round(self.kv.utilization, 4),
                "total_preemptions": self.scheduler.total_preemptions,
                "tables": tables,
                "block_owners": block_owners,
            }

    def get_request(self, req_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            rec = self._records.get(req_id)
            return rec.to_summary() if rec else None

    def list_requests(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            recs = sorted(self._records.values(), key=lambda x: x.req_id, reverse=True)[:limit]
            return [r.to_summary() for r in recs]
