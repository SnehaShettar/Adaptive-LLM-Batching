# Live Serving Engine (`adaptbatch/live/`)

## 1. Execution Mode Separation

AdaptiveBatch Studio enforces strict separation between three execution modes:

1. **`live_inference`** (`adaptbatch/live/engine.py`): Real wall-clock arrival timestamps (`time.monotonic()` / `time.time()`), real prompt tokenization, concurrent async request ingestion, live scheduling iterations, real PyTorch/Transformers prefill and decode steps, streaming SSE/WebSocket token output, cancellation, timeouts, and backpressure.
2. **`measured_trace_replay`** (`adaptbatch/gpu/run_real.py`, `benchmarks/`): Real PyTorch execution (`TorchExecutor`) replayed over deterministic virtual arrival clocks (`now += measured_step_time`).
3. **`discrete_event_simulation`** (`adaptbatch/engine.py`): Virtual-clock analytical/residual roofline simulation (`SimExecutor`) for rapid large-scale parameter sweeps.

## 2. Architecture & Lifecycle

- **API Gateway (`services/gateway/app.py`)** accepts `POST /api/v1/inference/submit`, `/batch`, and `/submit/stream`, validates inputs and context length, assigns a correlation ID, and enforces queue backpressure (`429 Too Many Requests` when `waiting >= max_waiting_requests`).
- **LiveServingEngine** runs a dedicated worker thread for PyTorch/Transformers forward passes so the FastAPI `asyncio` event loop remains responsive for SSE/WebSocket streaming and dashboard polling.
- **Model Adapters (`adaptbatch/live/model_adapters.py`)**:
  - `PagedGPT2Adapter`: Custom paged KV-cache + ragged attention for `tiny-random` (smoke tests), `gpt2`, and `distilgpt2` (`supports_iteration_control=True`).
  - `HFTransformersAdapter`: HuggingFace `AutoModelForCausalLM` with per-request `DynamicCache` under scheduler chunk-budget control for `Qwen/Qwen2.5-0.5B-Instruct`, `1.5B`, `3B`, and `Mistral-7B-Instruct-v0.3`.
  - External probes (`mlx_lm`, `vllm`) honestly report `supports_iteration_control=False` because native vLLM's internal engine owns iteration-level batching.

## 3. Unified Event Sequence

Both the Rich terminal monitor (`adaptbatch/cli.py`) and the dashboard (`LogsPage`, `OverviewPage`) consume `EventBus` events:

`REQUEST_RECEIVED` → `PROMPT_TOKENIZED` → `OUTPUT_LENGTH_PREDICTED` → `REQUEST_QUEUED` → `SCHEDULING_ITERATION_STARTED` → `CANDIDATE_BUDGETS_EVALUATED` → `KV_CACHE_CAPACITY_CHECKED` → `BATCH_SELECTED` → `PREFILL_EXECUTED` / `DECODE_EXECUTED` → `TOKEN_GENERATED` → `STEP_LATENCY_MEASURED` → `CONTROLLER_UPDATED` → `REQUEST_COMPLETED` (or `REQUEST_CANCELLED` / `REQUEST_FAILED`).
