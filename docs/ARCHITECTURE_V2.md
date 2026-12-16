# Architecture V2 — AdaptiveBatch Studio & HARP-Batch Platform

## 1. Design Principles

1. **Colocated Critical Scheduling Path:** The request queues, `BlockManager`, `Scheduler` (`static`, `dynamic`, `continuous`, `chunked`, `adaptive`, `harp`, optional `rl`), predictor cache, residual cost model, and inference executor stay in-process inside the **Scheduling & Inference Worker** so token-generation iterations never pay HTTP/RPC serialization overhead.
2. **Modular Microservices Outside the Critical Path:** API Gateway, Model Management & Training Registry, Benchmark Service, Telemetry & Observability Service, and Optimization Agent run as cleanly separated services/routers with well-defined contracts and Docker Compose service profiles.
3. **Three Explicitly Separated Execution Modes:**
   - `live_inference`: Actual wall-clock asynchronous request ingestion, real tokenization, real model prefill/decode, streaming SSE/WebSocket tokens.
   - `measured_trace_replay`: Real PyTorch/HF model execution driven by deterministic virtual-clock trace replay (`adaptbatch/gpu/run_real.py` + `TorchExecutor`).
   - `discrete_event_simulation`: Analytical/residual roofline simulation (`adaptbatch/engine.py` + `SimExecutor`).

---

## 2. System Architecture Diagram

```mermaid
flowchart LR
    UI["AdaptiveBatch Studio (React + TS + Vite)"]
    CLI["Rich Live CLI (adaptbatch.cli)"]
    GW["API Gateway (FastAPI :8000)\nAuth / Validation / SSE / WS / Correlation IDs"]
    
    subgraph Worker["Scheduling & Inference Worker (In-Process Critical Path)"]
        LE["LiveServingEngine (wall-clock asyncio loop)"]
        SE["SimEngine / TraceReplay (virtual clock)"]
        SCHED["Schedulers: static, dynamic, continuous,\nchunked, adaptive, harp, rl (experimental)"]
        KV["BlockManager + RiskAwareReservation"]
        PRED["OutputLengthPredictor Suite\n(EMA / ML / Semantic / Quantile + LRU Cache)"]
        COST["CostModel + ResidualLatencyModel"]
        EXEC["Model Adapters\n(Paged GPT-2, HF Qwen2.5/Mistral, MLX/vLLM ref)"]
        LE --> SCHED
        SE --> SCHED
        SCHED --> KV
        SCHED --> PRED
        SCHED --> COST
        LE --> EXEC
        SE --> EXEC
    end

    MS["Model Management & Registry Service\n(Artifact Validation, Champion/Challenger, Rollback)"]
    BS["Benchmark & Dataset Service\n(Sweeps, Ablations, Historical CSVs, Datasets)"]
    TS["Telemetry & Observability Service\n(Event Ring Buffer, SQLite Store, /metrics Prometheus)"]
    OA["Optimization Agent\n(Drift/Anomaly Detection, Approval-Gated Config)"]
    DB[("SQLite / PostgreSQL + Parquet/CSV")]

    UI -->|REST / SSE / WS| GW
    CLI -->|REST / WS / Local| GW
    GW --> Worker
    GW --> MS
    GW --> BS
    GW --> TS
    GW --> OA
    Worker -->|Events & Step Metrics| TS
    MS -->|Validated Predictors & Residuals| Worker
    BS --> Worker
    TS --> DB
    MS --> DB
    OA -->|Read Telemetry| TS
    OA -->|Read Experiments| BS
    OA -->|Approved Updates| GW
```

---

## 3. Live Request Lifecycle Diagram

```mermaid
sequenceDiagram
    participant Client as Client (UI / CLI)
    participant GW as API Gateway
    participant Eng as LiveServingEngine
    participant Pred as OutputPredictor
    participant Sched as HARP-Batch Scheduler
    participant KV as BlockManager
    participant Exec as Model Executor
    participant Tel as Telemetry Bus

    Client->>GW: POST /api/v1/inference/submit (prompt, slo, max_tokens)
    GW-->>Tel: REQUEST_RECEIVED (corr_id, req_id)
    GW->>Eng: enqueue(prompt, params)
    Eng->>Eng: tokenize(prompt)
    Eng-->>Tel: PROMPT_TOKENIZED (prompt_len)
    Eng->>Pred: predict(prompt_text, prompt_len, task, model)
    Pred-->>Eng: PredictionOutput(expected, q10, q50, q90, rank, unc)
    Eng-->>Tel: OUTPUT_LENGTH_PREDICTED
    Eng->>Sched: add_request(req, now)
    Eng-->>Tel: REQUEST_QUEUED
    loop Every Scheduling Iteration
        Eng->>Sched: schedule(now)
        Sched-->>Tel: SCHEDULING_ITERATION_STARTED
        Sched->>Sched: evaluate candidate budgets (side-effect-free)
        Sched-->>Tel: CANDIDATE_BUDGETS_EVALUATED
        Sched->>KV: check capacity & adaptive quantile reserve
        Sched-->>Tel: KV_CACHE_CAPACITY_CHECKED
        Sched-->>Tel: BATCH_SELECTED (items, preempted, explanation)
        Eng->>Exec: execute(batch)
        Exec-->>Eng: (step_dur, sampled_tokens)
        Eng-->>Tel: PREFILL_EXECUTED / DECODE_EXECUTED / TOKEN_GENERATED
        Eng-->>GW: stream token chunk (SSE/WS)
        GW-->>Client: token delta
        Eng-->>Tel: STEP_LATENCY_MEASURED
        Sched->>Sched: update feedback & residual EMA
        Sched-->>Tel: CONTROLLER_UPDATED
    end
    Eng-->>Tel: REQUEST_COMPLETED (ttft, tpot, e2e, slo_met)
```
