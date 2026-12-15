"""FastAPI API Gateway orchestrating the AdaptiveBatch Studio platform."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request as FastAPIRequest, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from adaptbatch.live.engine import BackpressureError, ContextLengthError, LiveServingEngine
from adaptbatch.live.events import EventBus
from adaptbatch.live.model_adapters import SUPPORTED_MODELS, probe_external_backends
from adaptbatch.live.types import LiveRequestSpec
from adaptbatch.schedulers import REGISTRY as SCHEDULER_REGISTRY
from services.agent import OptimizationAgent
from services.benchmark_service import BenchmarkService
from services.common import MetadataStore
from services.model_service import ModelManagementService
from services.telemetry import TelemetryService


# ---- Pydantic Schemas ----------------------------------------------------
class SubmitPromptRequest(BaseModel):
    prompt_text: str = Field(..., min_length=1, max_length=16000)
    task: str = Field(default="chat", pattern="^(chat|summarize|code|reasoning)$")
    max_output_tokens: int = Field(default=64, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    greedy: bool = True
    priority: int = Field(default=0, ge=-10, le=10)
    ttft_slo: float = Field(default=2.0, gt=0.01, le=60.0)
    tpot_slo: float = Field(default=0.10, gt=0.001, le=5.0)
    timeout_s: float = Field(default=60.0, gt=0.5, le=600.0)


class BatchPromptRequest(BaseModel):
    requests: List[SubmitPromptRequest] = Field(..., min_length=1, max_length=32)


class ReconfigureRequest(BaseModel):
    scheduler_name: Optional[str] = None
    model_id: Optional[str] = None
    num_blocks: Optional[int] = Field(default=None, ge=16, le=32768)
    ttft_slo: Optional[float] = Field(default=None, gt=0.01, le=60.0)
    tpot_slo: Optional[float] = Field(default=None, gt=0.001, le=5.0)
    token_budget: Optional[int] = Field(default=None, ge=16, le=16384)
    note: str = "User settings update"


class ImportArtifactRequest(BaseModel):
    path: str
    activate: bool = False
    expected_model: Optional[str] = None


class ActivateModelRequest(BaseModel):
    artifact_type: str = Field(..., pattern="^(output_length|step_latency)$")
    model_id: Optional[str] = None


class BenchmarkRunRequest(BaseModel):
    name: str = "Controlled Policy Comparison"
    execution_mode: str = Field(default="discrete_event_simulation")
    schedulers: List[str] = Field(default_factory=lambda: ["continuous", "chunked", "adaptive", "harp"])
    rate: float = Field(default=4.5, gt=0.1, le=100.0)
    num_requests: int = Field(default=80, ge=5, le=2000)
    burstiness: float = Field(default=1.0, ge=0.5, le=6.0)
    seed: int = 0
    num_blocks: int = Field(default=2048, ge=16, le=32768)
    inference_model: str = "Llama-2-7B"
    hardware: str = "A100-40GB"
    ttft_slo: float = Field(default=2.0, gt=0.01, le=60.0)
    tpot_slo: float = Field(default=0.10, gt=0.001, le=5.0)
    token_budget: int = Field(default=512, ge=16, le=8192)


class HardwareProfileRequest(BaseModel):
    model_name: str = "tiny-random"
    reps: int = Field(default=3, ge=1, le=10)


class PlatformContext:
    def __init__(
        self,
        *,
        model_id: Optional[str] = None,
        scheduler_name: Optional[str] = None,
        num_blocks: Optional[int] = None,
        database_url: Optional[str] = None,
        local_files_only: bool = False,
    ):
        self.event_bus = EventBus()
        self.store = MetadataStore(database_url=database_url)
        self.model_service = ModelManagementService()
        self.telemetry = TelemetryService(self.event_bus)
        self.benchmarks = BenchmarkService(self.store)

        mdl = model_id or os.environ.get("ADAPTBATCH_MODEL_ID", "tiny-random")
        sched = scheduler_name or os.environ.get("ADAPTBATCH_SCHEDULER", "harp")
        blocks = num_blocks or int(os.environ.get("ADAPTBATCH_NUM_BLOCKS", "256"))

        predictor = self.model_service.load_active_output_predictor()
        self.engine = LiveServingEngine(
            model_id=mdl,
            scheduler_name=sched,
            num_blocks=blocks,
            event_bus=self.event_bus,
            predictor=predictor,
            local_files_only=local_files_only,
        )
        res_mdl = self.model_service.load_active_latency_model(self.engine.cost_model)
        if res_mdl.is_learned:
            self.engine.reconfigure(residual_model=res_mdl)
        self.agent = OptimizationAgent(self.engine, self.telemetry, self.benchmarks, self.store)


def create_app(context: Optional[PlatformContext] = None) -> FastAPI:
    state_holder: Dict[str, PlatformContext] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ctx = context or PlatformContext()
        state_holder["ctx"] = ctx
        ctx.engine.start()
        try:
            yield
        finally:
            ctx.engine.stop(timeout_s=3.0)

    app = FastAPI(
        title="AdaptiveBatch Studio API",
        version="2.0.0",
        description="Hardware-Aware Predictive LLM Batching & Scheduling Platform (HARP-Batch)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_middleware(request: FastAPIRequest, call_next):
        corr_id = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = corr_id
        return response

    def get_ctx() -> PlatformContext:
        if "ctx" not in state_holder:
            state_holder["ctx"] = context or PlatformContext()
            state_holder["ctx"].engine.start()
        return state_holder["ctx"]

    def check_api_key(x_api_key: Optional[str] = Header(default=None)):
        expected = os.environ.get("ADAPTBATCH_API_KEY")
        if expected and x_api_key != expected:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

    # ---- Health & Prometheus ---------------------------------------------
    @app.get("/health")
    def health(ctx: PlatformContext = Depends(get_ctx)):
        return {"status": "ok", "timestamp": time.time(), "worker_running": ctx.engine._running}

    @app.get("/ready")
    def ready(ctx: PlatformContext = Depends(get_ctx)):
        return {"ready": True, "model_id": ctx.engine.model_id, "scheduler": ctx.engine.scheduler_name}

    @app.get("/metrics")
    def metrics(ctx: PlatformContext = Depends(get_ctx)):
        payload, ctype = ctx.telemetry.prometheus_payload()
        return Response(content=payload, media_type=ctype)

    # ---- Status & Models -------------------------------------------------
    @app.get("/api/v1/status")
    def get_status(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.engine.status()

    @app.get("/api/v1/models/supported")
    def get_supported_models():
        return {
            "models": [
                {
                    "model_id": m.model_id,
                    "family": m.family,
                    "adapter": m.adapter,
                    "max_context": m.max_context,
                    "approx_params": m.approx_params,
                    "notes": m.notes,
                    "smoke_only": m.smoke_only,
                }
                for m in SUPPORTED_MODELS.values()
            ],
            "schedulers": sorted(SCHEDULER_REGISTRY.keys()),
            "external_backends": probe_external_backends(),
        }

    # ---- Live Inference --------------------------------------------------
    @app.post("/api/v1/inference/submit", dependencies=[Depends(check_api_key)])
    async def submit_prompt(req: SubmitPromptRequest, request: FastAPIRequest, ctx: PlatformContext = Depends(get_ctx)):
        corr = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        try:
            rec = ctx.engine.submit(
                LiveRequestSpec(
                    prompt_text=req.prompt_text,
                    task=req.task,
                    max_output_tokens=req.max_output_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    greedy=req.greedy,
                    priority=req.priority,
                    ttft_slo=req.ttft_slo,
                    tpot_slo=req.tpot_slo,
                    timeout_s=req.timeout_s,
                    correlation_id=corr,
                ),
                loop=loop,
            )
            return rec.to_summary()
        except BackpressureError as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        except ContextLengthError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/inference/batch", dependencies=[Depends(check_api_key)])
    async def submit_batch(req: BatchPromptRequest, request: FastAPIRequest, ctx: PlatformContext = Depends(get_ctx)):
        loop = asyncio.get_running_loop()
        out = []
        for idx, item in enumerate(req.requests):
            corr = f"{request.headers.get('X-Correlation-ID', uuid.uuid4().hex[:8])}-{idx}"
            try:
                rec = ctx.engine.submit(
                    LiveRequestSpec(
                        prompt_text=item.prompt_text,
                        task=item.task,
                        max_output_tokens=item.max_output_tokens,
                        temperature=item.temperature,
                        top_p=item.top_p,
                        greedy=item.greedy,
                        priority=item.priority,
                        ttft_slo=item.ttft_slo,
                        tpot_slo=item.tpot_slo,
                        timeout_s=item.timeout_s,
                        correlation_id=corr,
                    ),
                    loop=loop,
                )
                out.append(rec.to_summary())
            except (BackpressureError, ContextLengthError) as exc:
                out.append({"error": str(exc), "correlation_id": corr})
        return {"submitted": len(out), "requests": out}

    @app.post("/api/v1/inference/submit/stream", dependencies=[Depends(check_api_key)])
    async def submit_and_stream(req: SubmitPromptRequest, request: FastAPIRequest, ctx: PlatformContext = Depends(get_ctx)):
        corr = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        try:
            rec = ctx.engine.submit(
                LiveRequestSpec(
                    prompt_text=req.prompt_text,
                    task=req.task,
                    max_output_tokens=req.max_output_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                    greedy=req.greedy,
                    priority=req.priority,
                    ttft_slo=req.ttft_slo,
                    tpot_slo=req.tpot_slo,
                    timeout_s=req.timeout_s,
                    correlation_id=corr,
                ),
                loop=loop,
            )
        except BackpressureError as exc:
            raise HTTPException(status_code=429, detail=str(exc))
        except ContextLengthError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        async def gen():
            yield f"data: {json.dumps({'type': 'queued', 'request': rec.to_summary()})}\n\n"
            async for chunk in ctx.engine.stream_tokens(rec.req_id):
                yield f"data: {json.dumps({'type': 'token', 'req_id': chunk.req_id, 'delta': chunk.delta_text, 'full_text': chunk.full_text, 'num_generated': chunk.num_generated, 'finished': chunk.finished, 'stop_reason': chunk.stop_reason})}\n\n"
            yield f"data: {json.dumps({'type': 'completed', 'request': rec.to_summary()})}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/api/v1/inference/requests")
    def list_requests(limit: int = 50, ctx: PlatformContext = Depends(get_ctx)):
        return {"requests": ctx.engine.list_requests(limit=limit)}

    @app.get("/api/v1/inference/requests/{req_id}")
    def get_request(req_id: int, ctx: PlatformContext = Depends(get_ctx)):
        rec = ctx.engine.get_request(req_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Request not found")
        return rec

    @app.post("/api/v1/inference/cancel/{req_id}", dependencies=[Depends(check_api_key)])
    def cancel_request(req_id: int, ctx: PlatformContext = Depends(get_ctx)):
        ok = ctx.engine.cancel(req_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Active request not found or already completed")
        return {"cancelled": True, "req_id": req_id}

    # ---- Scheduler, KV Cache, Telemetry & Streaming ----------------------
    @app.get("/api/v1/scheduler/snapshot")
    def scheduler_snapshot(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.engine.queue_snapshot()

    @app.get("/api/v1/kv-cache")
    def kv_cache_snapshot(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.engine.kv_snapshot()

    @app.get("/api/v1/telemetry/timeseries")
    def telemetry_timeseries(limit: int = 200, ctx: PlatformContext = Depends(get_ctx)):
        return {"points": ctx.telemetry.timeseries(limit=limit)}

    @app.get("/api/v1/logs")
    def get_logs(
        limit: int = 200,
        event_type: Optional[str] = None,
        req_id: Optional[int] = None,
        service: Optional[str] = None,
        since_id: int = 0,
        ctx: PlatformContext = Depends(get_ctx),
    ):
        return {
            "events": ctx.telemetry.logs(
                limit=limit,
                event_type=event_type,
                req_id=req_id,
                service=service,
                since_id=since_id,
            )
        }

    @app.get("/api/v1/events/stream")
    async def sse_events(ctx: PlatformContext = Depends(get_ctx)):
        loop = asyncio.get_running_loop()
        q = ctx.event_bus.subscribe_async(loop)

        async def gen():
            try:
                for ev in ctx.event_bus.recent(limit=25):
                    yield f"data: {json.dumps(ev)}\n\n"
                while True:
                    ev = await q.get()
                    yield f"data: {json.dumps(ev.to_dict())}\n\n"
            finally:
                ctx.event_bus.unsubscribe_async(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket):
        ctx = get_ctx()
        await websocket.accept()
        loop = asyncio.get_running_loop()
        q = ctx.event_bus.subscribe_async(loop)
        try:
            for ev in ctx.event_bus.recent(limit=25):
                await websocket.send_json(ev)
            while True:
                ev = await q.get()
                await websocket.send_json(ev.to_dict())
        except WebSocketDisconnect:
            pass
        finally:
            ctx.event_bus.unsubscribe_async(q)

    # ---- Model Registry & Training ---------------------------------------
    @app.get("/api/v1/registry")
    def registry_overview(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.model_service.overview()

    @app.post("/api/v1/registry/import", dependencies=[Depends(check_api_key)])
    def registry_import(req: ImportArtifactRequest, ctx: PlatformContext = Depends(get_ctx)):
        try:
            res = ctx.model_service.import_artifact(
                req.path, activate=req.activate, expected_model=req.expected_model
            )
            if req.activate:
                pred = ctx.model_service.load_active_output_predictor()
                res_m = ctx.model_service.load_active_latency_model(ctx.engine.cost_model)
                ctx.engine.reconfigure(predictor=pred, residual_model=res_m)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/registry/activate", dependencies=[Depends(check_api_key)])
    def registry_activate(req: ActivateModelRequest, ctx: PlatformContext = Depends(get_ctx)):
        try:
            res = ctx.model_service.activate(req.artifact_type, req.model_id)
            pred = ctx.model_service.load_active_output_predictor()
            res_m = ctx.model_service.load_active_latency_model(ctx.engine.cost_model)
            ctx.engine.reconfigure(predictor=pred, residual_model=res_m)
            return res
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/v1/registry/rollback", dependencies=[Depends(check_api_key)])
    def registry_rollback(artifact_type: str = Query(...), ctx: PlatformContext = Depends(get_ctx)):
        res = ctx.model_service.rollback(artifact_type)
        pred = ctx.model_service.load_active_output_predictor()
        res_m = ctx.model_service.load_active_latency_model(ctx.engine.cost_model)
        ctx.engine.reconfigure(predictor=pred, residual_model=res_m)
        return res

    @app.get("/api/v1/training/runs")
    def training_runs(ctx: PlatformContext = Depends(get_ctx)):
        return {"runs": ctx.model_service.list_training_runs()}

    # ---- Datasets --------------------------------------------------------
    @app.get("/api/v1/datasets")
    def datasets_list(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.benchmarks.list_datasets()

    @app.get("/api/v1/datasets/{dataset_id}/export")
    def dataset_export(dataset_id: str, ctx: PlatformContext = Depends(get_ctx)):
        info = ctx.benchmarks.list_datasets()
        for ds in info["datasets"]:
            if ds.get("id") == dataset_id and ds.get("file_path") and os.path.isfile(ds["file_path"]):
                return FileResponse(ds["file_path"], filename=os.path.basename(ds["file_path"]))
        raise HTTPException(status_code=404, detail="Dataset not found")

    # ---- Benchmarks & Historical Results ---------------------------------
    @app.post("/api/v1/benchmarks/run", dependencies=[Depends(check_api_key)])
    def run_benchmark(req: BenchmarkRunRequest, ctx: PlatformContext = Depends(get_ctx)):
        return ctx.benchmarks.start_benchmark(req.model_dump())

    @app.get("/api/v1/benchmarks/jobs")
    def list_benchmark_jobs(ctx: PlatformContext = Depends(get_ctx)):
        return {"jobs": ctx.benchmarks.list_jobs()}

    @app.get("/api/v1/benchmarks/jobs/{job_id}")
    def get_benchmark_job(job_id: str, ctx: PlatformContext = Depends(get_ctx)):
        job = ctx.benchmarks.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Benchmark job not found")
        return job

    @app.get("/api/v1/benchmarks/historical")
    def get_historical_benchmarks(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.benchmarks.load_historical_results()

    # ---- Hardware Profiler -----------------------------------------------
    @app.get("/api/v1/hardware")
    def get_hardware(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.benchmarks.hardware_info()

    @app.post("/api/v1/hardware/profile", dependencies=[Depends(check_api_key)])
    def profile_hardware(req: HardwareProfileRequest, ctx: PlatformContext = Depends(get_ctx)):
        return ctx.benchmarks.run_hardware_profile(model_name=req.model_name, reps=req.reps)

    # ---- Optimization Agent ----------------------------------------------
    @app.get("/api/v1/agent")
    def agent_state(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.agent.state()

    @app.post("/api/v1/agent/analyze", dependencies=[Depends(check_api_key)])
    def agent_analyze(ctx: PlatformContext = Depends(get_ctx)):
        return ctx.agent.analyze()

    @app.post("/api/v1/agent/recommendations/{rec_id}/approve", dependencies=[Depends(check_api_key)])
    def agent_approve(rec_id: str, ctx: PlatformContext = Depends(get_ctx)):
        try:
            return ctx.agent.approve_and_apply(rec_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/v1/agent/recommendations/{rec_id}/reject", dependencies=[Depends(check_api_key)])
    def agent_reject(rec_id: str, ctx: PlatformContext = Depends(get_ctx)):
        res = ctx.agent.reject(rec_id)
        if not res:
            raise HTTPException(status_code=404, detail="Recommendation not found")
        return res

    @app.post("/api/v1/agent/rollback", dependencies=[Depends(check_api_key)])
    def agent_rollback(ctx: PlatformContext = Depends(get_ctx)):
        try:
            return ctx.agent.rollback_last_change()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---- Settings & Research Overview ------------------------------------
    @app.get("/api/v1/settings")
    def get_settings(ctx: PlatformContext = Depends(get_ctx)):
        st = ctx.engine.status()
        return {
            "scheduler_name": st["scheduler"],
            "model_id": st["model_id"],
            "backend": st["backend"],
            "num_blocks": st["kv_total_blocks"],
            "ttft_slo": st["ttft_slo"],
            "tpot_slo": st["tpot_slo"],
            "available_schedulers": sorted(SCHEDULER_REGISTRY.keys()),
            "available_models": list(SUPPORTED_MODELS.keys()),
            "config_history": ctx.store.list_config_history(limit=15),
        }

    @app.post("/api/v1/settings", dependencies=[Depends(check_api_key)])
    def update_settings(req: ReconfigureRequest, ctx: PlatformContext = Depends(get_ctx)):
        if req.scheduler_name and req.scheduler_name not in SCHEDULER_REGISTRY:
            raise HTTPException(status_code=400, detail=f"Unknown scheduler {req.scheduler_name!r}")
        if req.model_id and req.model_id not in SUPPORTED_MODELS:
            raise HTTPException(status_code=400, detail=f"Unsupported model {req.model_id!r}")
        prev = ctx.engine.status()
        prev_cfg = {
            "scheduler_name": prev["scheduler"],
            "model_id": prev["model_id"],
            "num_blocks": prev["kv_total_blocks"],
            "ttft_slo": prev["ttft_slo"],
            "tpot_slo": prev["tpot_slo"],
        }
        sched_kw = {"token_budget": req.token_budget} if (req.token_budget and (req.scheduler_name or prev["scheduler"]) == "chunked") else None
        try:
            new_st = ctx.engine.reconfigure(
                scheduler_name=req.scheduler_name,
                model_id=req.model_id,
                num_blocks=req.num_blocks,
                ttft_slo=req.ttft_slo,
                tpot_slo=req.tpot_slo,
                scheduler_kwargs=sched_kw,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to reconfigure engine: {exc}")
        new_cfg = {
            "scheduler_name": new_st["scheduler"],
            "model_id": new_st["model_id"],
            "num_blocks": new_st["kv_total_blocks"],
            "ttft_slo": new_st["ttft_slo"],
            "tpot_slo": new_st["tpot_slo"],
        }
        ctx.store.record_config_change("user", req.note, new_cfg, prev_cfg)
        return new_st

    @app.get("/api/v1/research")
    def get_research_overview():
        return {
            "title": "Adaptive LLM Batching and Request Scheduling Using Hardware-Aware Predictive Learning and Dynamic Token Budget Optimization",
            "algorithm_name": "HARP-Batch (Hardware-Aware Risk-Adaptive Predictive Batching)",
            "problem_statement": (
                "Co-located LLM serving suffers from prefill-decode interference, heavy-tailed unknown output lengths, "
                "head-of-line blocking under FCFS, and analytical roofline mismatch on real hardware."
            ),
            "papers": [
                {"name": "Orca", "venue": "OSDI 2022", "idea": "Iteration-level scheduling & selective batching", "link": "https://www.usenix.org/conference/osdi22/presentation/yu"},
                {"name": "vLLM / PagedAttention", "venue": "SOSP 2023", "idea": "Non-contiguous paged KV blocks", "link": "https://arxiv.org/abs/2309.06180"},
                {"name": "Sarathi-Serve", "venue": "OSDI 2024", "idea": "Chunked prefill + decode coalescing", "link": "https://www.usenix.org/conference/osdi24/presentation/agrawal"},
                {"name": "DistServe", "venue": "OSDI 2024", "idea": "Prefill/decode disaggregation & SLO goodput", "link": "https://arxiv.org/abs/2401.09670"},
                {"name": "vLLM-LtR", "venue": "arXiv 2024", "idea": "Listwise learning-to-rank for SJF ordering", "link": "https://arxiv.org/abs/2408.15792"},
                {"name": "PARS", "venue": "arXiv 2025", "idea": "Pairwise margin ranking from prompts", "link": "https://arxiv.org/abs/2510.03243"},
                {"name": "TIE (Uncertainty-Aware)", "venue": "ICML / PMLR 2026", "idea": "Log-t distribution & tail-inflated expectation", "link": "https://proceedings.mlr.press/v306/zheng26ae.html"},
                {"name": "Tail-Aware (Beyond Prediction)", "venue": "ICML / PMLR 2026", "idea": "Prediction-free gamma boosting + cache preemption", "link": "https://proceedings.mlr.press/v306/li26n.html"},
                {"name": "DRLServe", "venue": "ECAI 2025", "idea": "RL-based adaptive prefill chunking (TAPPO)", "link": "https://doi.org/10.3233/FAIA250867"},
                {"name": "Vidur", "venue": "MLSys 2024", "idea": "Profiled operator modeling + simulation search", "link": "https://arxiv.org/abs/2405.05465"},
                {"name": "BurstGPT", "venue": "arXiv 2024", "idea": "Real-world bursty Azure OpenAI traces", "link": "https://arxiv.org/abs/2401.17644"},
                {"name": "Scaling Transformer Inference", "venue": "MLSys 2023", "idea": "Roofline FLOP/memory analysis & MQA", "link": "https://arxiv.org/abs/2211.05102"},
            ],
            "limitations": [
                "Single-node serving worker (no multi-node tensor parallelism or RDMA KV transfer).",
                "Custom paged KV-cache attention uses gather + SDPA rather than fused CUDA PagedAttention kernels.",
                "HF Transformers adapter uses per-sequence DynamicCache under scheduler budget control.",
                "RL scheduler extension is experimental and requires simulation calibration before deployment.",
            ],
        }

    return app


app = create_app()
