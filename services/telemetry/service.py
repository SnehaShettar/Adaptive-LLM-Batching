"""Telemetry and Observability Service: Prometheus export, time-series, and event logs."""
from __future__ import annotations

from collections import deque
import time
from typing import Any, Deque, Dict, List, Optional

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from adaptbatch.live.events import EventBus, RuntimeEvent


class TelemetryService:
    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus
        self.registry = CollectorRegistry()
        self.req_submitted = Counter(
            "adaptbatch_requests_submitted_total", "Total submitted live requests", registry=self.registry
        )
        self.req_completed = Counter(
            "adaptbatch_requests_completed_total", "Total completed live requests", registry=self.registry
        )
        self.tok_generated = Counter(
            "adaptbatch_tokens_generated_total", "Total generated output tokens", registry=self.registry
        )
        self.preemptions = Counter(
            "adaptbatch_preemptions_total", "Total preemptions triggered", registry=self.registry
        )
        self.kv_util_gauge = Gauge(
            "adaptbatch_kv_utilization", "Current KV-cache block utilization", registry=self.registry
        )
        self.budget_gauge = Gauge(
            "adaptbatch_token_budget", "Current adaptive token budget", registry=self.registry
        )
        self.waiting_gauge = Gauge(
            "adaptbatch_waiting_requests", "Waiting requests in queue", registry=self.registry
        )
        self.running_gauge = Gauge(
            "adaptbatch_running_requests", "Running requests in batch", registry=self.registry
        )
        self.step_latency_hist = Histogram(
            "adaptbatch_step_latency_seconds", "Measured iteration latency", registry=self.registry
        )

        self._timeseries: Deque[Dict[str, Any]] = deque(maxlen=600)
        self._last_budget = 0
        self._last_kv_util = 0.0
        self._last_waiting = 0
        self._last_running = 0
        self._last_pred_s = 0.0
        self._unsub = self.event_bus.subscribe_sync(self._on_event)

    def _on_event(self, ev: RuntimeEvent) -> None:
        et = ev.event_type
        p = ev.payload
        if et == "REQUEST_RECEIVED":
            self.req_submitted.inc()
        elif et == "TOKEN_GENERATED":
            self.tok_generated.inc()
        elif et == "REQUEST_COMPLETED":
            self.req_completed.inc()
        elif et == "PREEMPTION_TRIGGERED":
            self.preemptions.inc()
        elif et == "KV_CACHE_CAPACITY_CHECKED":
            u = float(p.get("utilization", 0.0))
            self._last_kv_util = u
            self.kv_util_gauge.set(u)
        elif et == "SCHEDULING_ITERATION_STARTED":
            self._last_waiting = int(p.get("waiting", 0))
            self._last_running = int(p.get("running", 0))
            self.waiting_gauge.set(self._last_waiting)
            self.running_gauge.set(self._last_running)
        elif et == "CONTROLLER_UPDATED":
            b = int(p.get("budget", 0) or 0)
            if b > 0:
                self._last_budget = b
                self.budget_gauge.set(b)
        elif et == "STEP_LATENCY_MEASURED":
            meas = float(p.get("measured_s", 0.0))
            pred = float(p.get("predicted_s", 0.0))
            self._last_pred_s = pred
            self.step_latency_hist.observe(meas)
            self._timeseries.append({
                "t": ev.timestamp,
                "iteration": ev.iteration,
                "measured_ms": round(meas * 1000.0, 3),
                "predicted_ms": round(pred * 1000.0, 3),
                "budget": self._last_budget,
                "kv_util": round(self._last_kv_util * 100.0, 2),
                "waiting": self._last_waiting,
                "running": self._last_running,
            })

    def prometheus_payload(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    def timeseries(self, limit: int = 200) -> List[Dict[str, Any]]:
        pts = list(self._timeseries)
        return pts[-limit:] if limit > 0 else pts

    def logs(
        self,
        *,
        limit: int = 200,
        event_type: Optional[str] = None,
        req_id: Optional[int] = None,
        service: Optional[str] = None,
        since_id: int = 0,
    ) -> List[Dict[str, Any]]:
        return self.event_bus.recent(
            limit=limit,
            event_type=event_type,
            req_id=req_id,
            service=service,
            since_id=since_id,
        )
