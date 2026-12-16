"""Unified event bus for terminal CLI, live serving engine, and dashboard telemetry."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import asdict, dataclass, field
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional


EVENT_TYPES = (
    "REQUEST_RECEIVED",
    "PROMPT_TOKENIZED",
    "OUTPUT_LENGTH_PREDICTED",
    "REQUEST_QUEUED",
    "SCHEDULING_ITERATION_STARTED",
    "CANDIDATE_BUDGETS_EVALUATED",
    "KV_CACHE_CAPACITY_CHECKED",
    "BATCH_SELECTED",
    "PREFILL_EXECUTED",
    "DECODE_EXECUTED",
    "TOKEN_GENERATED",
    "STEP_LATENCY_MEASURED",
    "CONTROLLER_UPDATED",
    "PREEMPTION_TRIGGERED",
    "REQUEST_COMPLETED",
    "REQUEST_CANCELLED",
    "REQUEST_FAILED",
)


@dataclass
class RuntimeEvent:
    event_id: int
    timestamp: float
    service: str
    event_type: str
    execution_mode: str
    level: str = "INFO"
    req_id: Optional[int] = None
    correlation_id: Optional[str] = None
    iteration: Optional[int] = None
    message: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class EventBus:
    """Thread-safe + asyncio-compatible event ring buffer and pub-sub hub."""

    def __init__(self, maxlen: int = 3000):
        self._events: Deque[RuntimeEvent] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._counter = 0
        self._sync_subs: List[Callable[[RuntimeEvent], None]] = []
        self._async_subs: List[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def emit(
        self,
        event_type: str,
        *,
        service: str = "worker",
        execution_mode: str = "live_inference",
        level: str = "INFO",
        req_id: Optional[int] = None,
        correlation_id: Optional[str] = None,
        iteration: Optional[int] = None,
        message: str = "",
        payload: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> RuntimeEvent:
        with self._lock:
            self._counter += 1
            ev = RuntimeEvent(
                event_id=self._counter,
                timestamp=timestamp if timestamp is not None else time.time(),
                service=service,
                event_type=event_type,
                execution_mode=execution_mode,
                level=level,
                req_id=req_id,
                correlation_id=correlation_id,
                iteration=iteration,
                message=message,
                payload=dict(payload or {}),
            )
            self._events.append(ev)
            sync_subs = list(self._sync_subs)
            async_subs = list(self._async_subs)

        for cb in sync_subs:
            try:
                cb(ev)
            except Exception:
                pass

        for loop, q in async_subs:
            try:
                if not loop.is_closed():
                    loop.call_soon_threadsafe(self._put_nonblocking, q, ev)
            except Exception:
                pass
        return ev

    @staticmethod
    def _put_nonblocking(q: asyncio.Queue, ev: RuntimeEvent) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(ev)
        except asyncio.QueueFull:
            pass

    def recent(
        self,
        limit: int = 200,
        event_type: Optional[str] = None,
        req_id: Optional[int] = None,
        service: Optional[str] = None,
        since_id: int = 0,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        out = []
        for ev in items:
            if ev.event_id <= since_id:
                continue
            if event_type and ev.event_type != event_type:
                continue
            if req_id is not None and ev.req_id != req_id:
                continue
            if service and ev.service != service:
                continue
            out.append(ev.to_dict())
        if limit > 0 and len(out) > limit:
            out = out[-limit:]
        return out

    def subscribe_sync(self, cb: Callable[[RuntimeEvent], None]) -> Callable[[], None]:
        with self._lock:
            self._sync_subs.append(cb)
        def unsub():
            with self._lock:
                if cb in self._sync_subs:
                    self._sync_subs.remove(cb)
        return unsub

    def subscribe_async(self, loop: asyncio.AbstractEventLoop, maxsize: int = 500) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._async_subs.append((loop, q))
        return q

    def unsubscribe_async(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._async_subs = [(lp, qq) for lp, qq in self._async_subs if qq is not q]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
