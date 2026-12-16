"""Comprehensive tests for AdaptiveBatch Studio V2 & HARP-Batch."""
from __future__ import annotations

import copy
import json
import os
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from adaptbatch.cost_model import CostModel, GPUSpec, ModelSpec, ResidualLatencyModel
from adaptbatch.engine import SimExecutor, run as sim_run
from adaptbatch.kv_cache import BlockManager, RiskAwareKVPolicy
from adaptbatch.live.engine import BackpressureError, ContextLengthError, LiveServingEngine
from adaptbatch.live.events import EventBus
from adaptbatch.live.types import LiveRequestSpec
from adaptbatch.metrics import summarize
from adaptbatch.predictor import (
    ArtifactLinearQuantilePredictor,
    EMAOutputPredictorV2,
    MedianBaselinePredictor,
)
from adaptbatch.registry import ArtifactValidationError, ModelRegistry, validate_artifact_dir
from adaptbatch.schedulers import make_scheduler
from adaptbatch.workload import WorkloadConfig, generate
from services.gateway.app import PlatformContext, create_app


def test_prediction_interfaces_and_monotonic_quantiles():
    ema = EMAOutputPredictorV2(prior=100.0)
    ema.update("chat", 80)
    out = ema.predict_rich(prompt_text="Hello world", prompt_len=3, task="chat", max_output_tokens=200)
    assert 1.0 <= out.q10 <= out.q50 <= out.q90 <= 200.0
    assert out.cached is False
    out2 = ema.predict_rich(prompt_text="Hello world", prompt_len=3, task="chat", max_output_tokens=200)
    assert out2.cached is True

    med = MedianBaselinePredictor("task_median").fit(["chat", "chat", "code"], [40, 60, 300])
    assert med.predict_rich(task="code").q50 == 300.0
    assert med.predict_rich(task="chat").q50 == 50.0

    ridge = ArtifactLinearQuantilePredictor.fit_ridge(
        prompts=["short chat", "summarize this", "write python code class def"],
        prompt_lens=[4, 8, 12],
        tasks=["chat", "summarize", "code"],
        lengths=[30, 20, 200],
        use_tfidf=True,
    )
    rp = ridge.predict_rich(prompt_text="write python code class def", prompt_len=12, task="code")
    assert 1.0 <= rp.q10 <= rp.q50 <= rp.q90


def test_residual_latency_nonnegative_and_transfer():
    cm = CostModel(GPUSpec(), ModelSpec())
    batches = [[(32, 0)], [(128, 0)], [(1, 64), (1, 64)], [(1, 256)] * 8]
    meas = [cm.step_time(b) * 1.25 for b in batches]
    res = ResidualLatencyModel.fit_linear_residual(cm, batches, meas)
    pred, q10, q90, comp, mem = res.predict_step([(64, 0), (1, 128)], kv_util=0.4)
    assert pred > 0 and 0 < q10 <= pred <= q90
    assert comp >= 0 and mem >= 0

    # Extreme OOD input still produces safe clamped positive estimate
    ood_pred, *_ = res.predict_step([(99999, 0)], kv_util=1.0)
    assert ood_pred > 0 and np.isfinite(ood_pred)

    tx = res.transfer_adapt(batches[:2], [m * 1.5 for m in meas[:2]], cm, mode="head_only")
    assert tx.predict_step([(32, 0)])[0] > 0


def test_artifact_validator_blocks_pickle_and_imports_safe(tmp_path):
    bad_dir = tmp_path / "bad_art"
    bad_dir.mkdir()
    (bad_dir / "model.pkl").write_bytes(b"unsafe")
    with pytest.raises(ArtifactValidationError, match="Disallowed unsafe serialization"):
        validate_artifact_dir(str(bad_dir))

    # Safe NPZ artifact passes validation and imports into ModelRegistry
    good_dir = tmp_path / "good_out"
    ridge = ArtifactLinearQuantilePredictor.fit_ridge(
        ["hi", "code def foo():"], [2, 5], ["chat", "code"], [25, 180]
    )
    ridge.save_safe(str(good_dir))
    (good_dir / "manifest.json").write_text(json.dumps({
        "schema_version": "2.0.0",
        "artifact_type": "output_length",
        "model_id": "test_ridge",
        "model_family": "ridge",
        "version": "2.0.0",
        "serialization": "npz",
        "feature_names": ["f0", "f1"],
        "target_definition": "log1p_output_tokens",
        "target_inference_model": "universal",
        "hardware_target": "cpu",
        "dataset_version": "v2.0.0",
        "evaluation_metrics": {"mae": 12.0},
    }))
    reg = ModelRegistry(root_dir=str(tmp_path / "reg"))
    assert reg.list_models()["fallback_output_active"] is True
    reg.import_artifact(str(good_dir), activate=True)
    assert reg.list_models()["active_output_length"] == "test_ridge"
    loaded = reg.load_active_output_predictor()
    assert loaded.version.startswith("test_ridge")
    reg.rollback("output_length")
    assert reg.list_models()["fallback_output_active"] is True


def test_harp_candidate_eval_is_side_effect_free_and_completes():
    cm = CostModel(GPUSpec(), ModelSpec())
    reqs = generate(WorkloadConfig(rate=4.5, duration=45.0, seed=11))
    kv = BlockManager(cm.num_blocks(16), 16)
    sched = make_scheduler("harp", kv, cost_model=cm)
    res = sim_run(sched, copy.deepcopy(reqs), SimExecutor(cm))
    kv.check_invariants()
    assert kv.num_used == 0
    assert all(r.finish_time is not None and r.num_generated == r.output_len for r in res.requests)
    st = sched.stats()
    assert "budget" in st and "candidates" in st


def test_risk_aware_kv_policy_adapts():
    kv = BlockManager(100, 16)
    pol = RiskAwareKVPolicy("adaptive_quantile")
    reqs = generate(WorkloadConfig(rate=2.0, num_requests=5, seed=1))
    for r in reqs:
        r.predicted_q50 = 100.0
        r.predicted_q90 = 300.0
        kv.grow(r.req_id, 16)
    low_res = pol.compute_reserve_blocks(kv, reqs, recent_preemption_rate=0.0)
    high_res = pol.compute_reserve_blocks(kv, reqs, recent_preemption_rate=0.5)
    assert high_res >= low_res >= 0


def test_live_serving_concurrent_cancel_backpressure_and_events():
    bus = EventBus()
    eng = LiveServingEngine(
        model_id="tiny-random",
        scheduler_name="harp",
        num_blocks=128,
        max_waiting_requests=3,
        event_bus=bus,
    )
    eng.start()
    try:
        # Context length validation
        with pytest.raises(ContextLengthError):
            eng.submit(LiveRequestSpec(prompt_text="hi", max_output_tokens=2000))

        # Concurrent requests
        r1 = eng.submit(LiveRequestSpec(prompt_text="First prompt", max_output_tokens=10))
        r2 = eng.submit(LiveRequestSpec(prompt_text="Second prompt", max_output_tokens=10))
        r3 = eng.submit(LiveRequestSpec(prompt_text="Third prompt to cancel", max_output_tokens=40))
        eng.cancel(r3.req_id)

        deadline = time.time() + 10.0
        while time.time() < deadline:
            if r1.request.finish_time is not None and r2.request.finish_time is not None and r3.request.finish_time is not None:
                break
            time.sleep(0.05)

        assert r1.request.num_generated == 10
        assert r2.request.num_generated == 10
        assert r3.request.cancelled is True
        assert eng.kv.num_used == 0
        eng.kv.check_invariants()

        ev_types = {e["event_type"] for e in bus.recent(limit=500)}
        for expected in (
            "REQUEST_RECEIVED",
            "PROMPT_TOKENIZED",
            "OUTPUT_LENGTH_PREDICTED",
            "REQUEST_QUEUED",
            "SCHEDULING_ITERATION_STARTED",
            "BATCH_SELECTED",
            "TOKEN_GENERATED",
            "STEP_LATENCY_MEASURED",
            "REQUEST_COMPLETED",
            "REQUEST_CANCELLED",
        ):
            assert expected in ev_types, f"Missing event {expected}"
    finally:
        eng.stop()


def test_gateway_api_end_to_end(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'api_test.db'}"
    ctx = PlatformContext(model_id="tiny-random", scheduler_name="harp", database_url=db_url)
    app = create_app(ctx)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/metrics").status_code == 200
        assert client.get("/api/v1/status").status_code == 200
        assert client.get("/api/v1/models/supported").status_code == 200
        assert client.get("/api/v1/registry").status_code == 200
        assert client.get("/api/v1/datasets").status_code == 200
        assert client.get("/api/v1/benchmarks/historical").status_code == 200
        assert client.get("/api/v1/research").status_code == 200

        # Submit batch of concurrent prompts
        b = client.post("/api/v1/inference/batch", json={
            "requests": [
                {"prompt_text": "Explain KV cache", "task": "chat", "max_output_tokens": 6},
                {"prompt_text": "def fib(n):", "task": "code", "max_output_tokens": 6},
            ]
        })
        assert b.status_code == 200
        time.sleep(0.6)
        assert client.get("/api/v1/scheduler/snapshot").status_code == 200
        assert client.get("/api/v1/kv-cache").status_code == 200
        assert client.get("/api/v1/logs?limit=20").status_code == 200

        # Hardware profile & Optimization agent analyze/approve/rollback
        prof = client.post("/api/v1/hardware/profile", json={"model_name": "tiny-random", "reps": 2})
        assert prof.status_code == 200 and len(prof.json()["points"]) > 0

        ag = client.post("/api/v1/agent/analyze")
        assert ag.status_code == 200
        assert len(ag.json()["recommendations"]) >= 1

        # Settings reconfiguration
        st = client.post("/api/v1/settings", json={"scheduler_name": "continuous", "note": "test switch"})
        assert st.status_code == 200 and st.json()["scheduler"] == "continuous"
