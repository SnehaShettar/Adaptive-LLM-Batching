"""Optimization Agent operating strictly outside the critical scheduling path.

Uses deterministic statistical anomaly/drift/memory-pressure detection over
read-only telemetry tools, optional approval-gated config updates, and full
rollback history. Measures its own analysis overhead separately.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import uuid

import numpy as np

from adaptbatch.live.engine import LiveServingEngine
from services.benchmark_service.service import BenchmarkService
from services.common.storage import MetadataStore
from services.telemetry.service import TelemetryService


class OptimizationAgent:
    def __init__(
        self,
        engine: LiveServingEngine,
        telemetry: TelemetryService,
        benchmarks: BenchmarkService,
        store: MetadataStore,
    ):
        self.engine = engine
        self.telemetry = telemetry
        self.benchmarks = benchmarks
        self.store = store
        self.last_analysis_ms: float = 0.0
        self.last_summary: str = "Agent idle — run analysis to inspect live telemetry and workload drift."

    # ---- Restricted read-only toolset ------------------------------------
    def read_telemetry(self) -> Dict[str, Any]:
        return self.engine.status()

    def inspect_scheduler_decisions(self, limit: int = 50) -> List[Dict[str, Any]]:
        return self.engine.queue_snapshot().get("decisions", [])[-limit:]

    def read_prediction_errors(self) -> Dict[str, Any]:
        reqs = self.engine.list_requests(limit=100)
        errs = []
        step_errs = []
        for r in reqs:
            if r.get("finish_time") is not None and r.get("predicted_output_len"):
                errs.append(abs(float(r["num_generated"]) - float(r["predicted_output_len"])))
        for d in self.inspect_scheduler_decisions(100):
            if d.get("predicted_step_s", 0) > 0 and d.get("measured_step_s", 0) > 0:
                step_errs.append(
                    abs(d["measured_step_s"] - d["predicted_step_s"]) / d["measured_step_s"]
                )
        return {
            "completed_samples": len(errs),
            "output_len_mae": round(float(np.mean(errs)), 2) if errs else None,
            "step_latency_mape": round(float(np.mean(step_errs)), 4) if step_errs else None,
        }

    def inspect_memory_pressure(self) -> Dict[str, Any]:
        kv = self.engine.kv_snapshot()
        return {
            "utilization": kv["utilization"],
            "reserved_blocks": kv["reserved_blocks"],
            "total_preemptions": kv["total_preemptions"],
        }

    # ---- Deterministic analysis & recommendation synthesis ----------------
    def analyze(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        status = self.read_telemetry()
        decisions = self.inspect_scheduler_decisions(60)
        pred_errs = self.read_prediction_errors()
        mem = self.inspect_memory_pressure()

        findings: List[Dict[str, Any]] = []
        created: List[Dict[str, Any]] = []

        # 1) Legacy policy detection vs HARP-Batch
        if status["scheduler"] in ("static", "dynamic", "continuous", "adaptive"):
            rec = {
                "id": f"rec_{uuid.uuid4().hex[:8]}",
                "category": "policy_upgrade",
                "severity": "info",
                "title": f"Switch active policy from {status['scheduler']} to HARP-Batch",
                "rationale": (
                    "HARP-Batch combines roofline-residual step prediction, quantile KV reservation, "
                    "and multi-objective candidate budget scoring to protect tail latency."
                ),
                "evidence": {"current_scheduler": status["scheduler"], "ttft_p99_ms": status["ttft_p99_ms"]},
                "action": {"type": "reconfigure", "params": {"scheduler_name": "harp"}},
                "estimated_effect": "Reduces P99 TTFT oscillation and preemption thrashing under mixed loads",
                "confidence": "high",
                "status": "pending",
            }
            findings.append(rec)

        # 2) Fallback predictor/residual warning
        if status.get("fallback_active"):
            rec = {
                "id": f"rec_{uuid.uuid4().hex[:8]}",
                "category": "model_retraining",
                "severity": "warning",
                "title": "Active predictor is using v1 EMA / analytical roofline fallback",
                "rationale": (
                    "No trained semantic output-length or residual step-latency artifact is currently active. "
                    "Importing validated artifacts from Model Laboratory or Colab notebooks unlocks prompt-aware predictions."
                ),
                "evidence": {"predictor": status.get("predictor"), "fallback_active": True},
                "action": {"type": "recommend_training", "params": {"notebook": "01_Output_Length_Prediction.ipynb"}},
                "estimated_effect": "Improves length ranking accuracy and step-time calibration",
                "confidence": "high",
                "status": "pending",
            }
            findings.append(rec)

        # 3) Latency / step prediction drift
        mape = pred_errs.get("step_latency_mape")
        if mape is not None and mape > 0.25:
            rec = {
                "id": f"rec_{uuid.uuid4().hex[:8]}",
                "category": "latency_drift",
                "severity": "warning",
                "title": f"Step-latency prediction MAPE elevated ({mape*100:.1f}%)",
                "rationale": "Analytical roofline predictions diverge from measured device execution by >25%.",
                "evidence": pred_errs,
                "action": {"type": "recommend_profile", "params": {"endpoint": "/api/v1/hardware/profile"}},
                "estimated_effect": "Recalibrates roofline knee and residual correction",
                "confidence": "medium",
                "status": "pending",
            }
            findings.append(rec)

        # 4) KV memory pressure & preemption anomaly
        if mem["utilization"] > 0.80 or mem["total_preemptions"] > 2:
            rec = {
                "id": f"rec_{uuid.uuid4().hex[:8]}",
                "category": "memory_pressure",
                "severity": "critical" if mem["total_preemptions"] > 5 else "warning",
                "title": "Elevated KV-cache utilization / preemption activity",
                "rationale": (
                    f"KV utilization at {mem['utilization']*100:.1f}% with {mem['total_preemptions']} total preemptions. "
                    "Increasing KV block capacity or tightening HARP quantile reserve reduces recomputation."
                ),
                "evidence": mem,
                "action": {"type": "reconfigure", "params": {"num_blocks": max(status["kv_total_blocks"] + 128, 384)}},
                "estimated_effect": "Increases KV headroom and reduces recomputation preemptions",
                "confidence": "high",
                "status": "pending",
            }
            findings.append(rec)

        # 5) Output-length prediction error drift
        mae = pred_errs.get("output_len_mae")
        if mae is not None and mae > 40.0:
            rec = {
                "id": f"rec_{uuid.uuid4().hex[:8]}",
                "category": "prediction_drift",
                "severity": "warning",
                "title": f"Output-length prediction MAE is {mae:.1f} tokens",
                "rationale": "Prompt response lengths have drifted from the active predictor's priors.",
                "evidence": pred_errs,
                "action": {"type": "recommend_training", "params": {"notebook": "01_Output_Length_Prediction.ipynb"}},
                "estimated_effect": "Lowers HOL blocking and misprediction tail growth",
                "confidence": "medium",
                "status": "pending",
            }
            findings.append(rec)

        existing_titles = {r["title"] for r in self.store.list_recommendations(limit=20) if r["status"] == "pending"}
        for rec in findings:
            if rec["title"] not in existing_titles:
                self.store.save_recommendation(rec)
                created.append(rec)

        self.last_analysis_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.last_summary = (
            f"Analyzed {len(decisions)} recent iterations in {self.last_analysis_ms:.2f} ms: "
            f"{len(findings)} active observations ({len(created)} newly recorded)."
        )
        return self.state()

    def approve_and_apply(self, rec_id: str) -> Dict[str, Any]:
        recs = {r["id"]: r for r in self.store.list_recommendations(limit=100)}
        rec = recs.get(rec_id)
        if not rec:
            raise ValueError(f"Recommendation {rec_id!r} not found")
        action = rec.get("action", {})
        if action.get("type") == "reconfigure":
            prev_status = self.engine.status()
            prev_cfg = {
                "scheduler_name": prev_status["scheduler"],
                "num_blocks": prev_status["kv_total_blocks"],
                "ttft_slo": prev_status["ttft_slo"],
                "tpot_slo": prev_status["tpot_slo"],
            }
            params = action.get("params", {})
            new_status = self.engine.reconfigure(**params)
            new_cfg = {
                "scheduler_name": new_status["scheduler"],
                "num_blocks": new_status["kv_total_blocks"],
                "ttft_slo": new_status["ttft_slo"],
                "tpot_slo": new_status["tpot_slo"],
            }
            self.store.record_config_change("optimization_agent", rec["title"], new_cfg, prev_cfg)
            self.store.update_recommendation_status(rec_id, "applied")
            return {"applied": True, "rec_id": rec_id, "status": new_status}
        # Advisory-only recommendations mark as approved
        self.store.update_recommendation_status(rec_id, "approved")
        return {"applied": False, "approved_advisory": True, "rec_id": rec_id}

    def reject(self, rec_id: str) -> Optional[Dict[str, Any]]:
        return self.store.update_recommendation_status(rec_id, "rejected")

    def rollback_last_change(self) -> Dict[str, Any]:
        hist = self.store.list_config_history(limit=5)
        if not hist:
            raise ValueError("No configuration changes recorded to roll back.")
        last = hist[0]
        prev = last["previous"]
        cur = last["config"]
        new_status = self.engine.reconfigure(
            scheduler_name=prev.get("scheduler_name"),
            num_blocks=prev.get("num_blocks"),
            ttft_slo=prev.get("ttft_slo"),
            tpot_slo=prev.get("tpot_slo"),
        )
        self.store.record_config_change("rollback", f"Rollback of change #{last['id']}", prev, cur)
        return {"rolled_back": True, "restored": prev, "status": new_status}

    def state(self) -> Dict[str, Any]:
        return {
            "summary": self.last_summary,
            "analysis_overhead_ms": self.last_analysis_ms,
            "prediction_errors": self.read_prediction_errors(),
            "memory_pressure": self.inspect_memory_pressure(),
            "recommendations": self.store.list_recommendations(limit=30),
            "config_history": self.store.list_config_history(limit=20),
        }
