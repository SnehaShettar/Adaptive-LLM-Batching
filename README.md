# ATLAS V3 | Adaptive LLM batching

[GPU experiment report](docs/RTX_4500_V3.md) · [Recorded runs](results/v3/runs)

Open `frontend/public/atlas-v3.html` locally for an offline review. The ATLAS app has the same dashboard under GPU Results. V3 adds 126 measured RTX scheduler replays, 36 fixed-batch Qwen trials, DistilBERT evaluation and the calibration recheck. The failed calibration remains excluded from live defaults. V4 hardware validation is pending.

## Existing V2 platform

**Team 1 · Project No. 14** — Bhoomi B, Sneha, Sanket Y U  
**Development Branch:** `version/Bhoomi`  
**Platform:** **AdaptiveBatch Studio** · **Algorithm:** **HARP-Batch** (*Hardware-Aware Risk-Adaptive Predictive Batching*)

This repository extends the original simulation & PyTorch paged KV-cache LLM serving system into a full-stack real-time serving, benchmarking, ML prediction, and observability platform while preserving every original scheduling policy and historical benchmark artifact.

---

## 1. Scheduling Policies

| Policy | Summary | Reference |
|---|---|---|
| `static` | Wait for a full batch, run padded to completion | Naive `model.generate()` |
| `dynamic` | Batch full or `max_wait` timeout, run to completion | Triton / TF-Serving style |
| `continuous` | Iteration-level prefill-first FCFS | Orca (OSDI'22), vLLM v0 |
| `chunked` | Decode-first + fixed `token_budget` chunked prefill | Sarathi-Serve (OSDI'24) |
| `adaptive` (v1) | Roofline-knee binary search, SJF+aging, per-task EMA, 10% KV reserve | Version 1 baseline |
| **`harp`** (v2) | **HARP-Batch**: Roofline + learned residual latency, semantic/quantile output prediction, adaptive quantile KV reserve, side-effect-free multi-objective candidate search | Version 2 contribution (`adaptbatch/schedulers/harp.py`) |
| `rl` (exp.) | Bounded-action RL budget multiplier over HARP safety constraints | Experimental extension (`adaptbatch/schedulers/rl_policy.py`) |

---

## 2. Quick Start

### Python Environment & Tests
```bash
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-v2.txt
.venv/bin/python -m pytest -q
```

### Live Serving Platform (Backend + React Dashboard)
```bash
# Terminal 1: FastAPI API Gateway + LiveServingEngine (uses pretrained distilgpt2 or tiny-random)
ADAPTBATCH_MODEL_ID=distilgpt2 ADAPTBATCH_SCHEDULER=harp \
  .venv/bin/python -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000

# Terminal 2: AdaptiveBatch Studio React + TypeScript Dashboard
cd frontend && npm install && npm run dev
```
Open `http://127.0.0.1:5173/`.

### CLI Commands (Simulation + Live Terminal Demo)
```bash
# Original v1 simulation commands (preserved)
.venv/bin/python -m adaptbatch.cli simulate --scheduler adaptive --rate 4.5
.venv/bin/python -m adaptbatch.cli compare --rate 4.5

# Live concurrent wall-clock batch execution with Rich event stream
.venv/bin/python -m adaptbatch.cli bench-concurrent --model distilgpt2 --scheduler harp --count 4 --max-tokens 16

# Import & validate trained model artifact
.venv/bin/python -m adaptbatch.cli import-model --path models/output_length/tfidf_ridge_v2 --activate

# Live hardware profiling
.venv/bin/python -m adaptbatch.cli profile-hw --model tiny-random --reps 3
```

---

## 3. Repository Layout (v1 Preserved + v2 Extensions)

- `adaptbatch/`: Core request, workload, paged `BlockManager`, `CostModel` + `ResidualLatencyModel`, `OutputLengthPredictor` + V2 predictor suite, virtual-clock `engine.py`, `schedulers/` (`static`, `continuous`, `chunked`, `adaptive`, `harp`, `rl`), `gpu/` PyTorch paged engine & profiler, `live/` wall-clock async serving engine & adapters (`PagedGPT2Adapter`, `HFTransformersAdapter`), and `registry/` safe artifact validation.
- `services/`: Modular microservices (`gateway`, `telemetry`, `model_service`, `benchmark_service`, `agent`, `common/storage.py`).
- `frontend/`: **AdaptiveBatch Studio** (React, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query, 15 full routes).
- `datasets/`: Versioned prompt-length, measured step-latency, and BurstGPT-style arrival datasets (`datasets/build_datasets.py`, `datasets/manifest.json`).
- `models/`: Safe-serialized (`manifest.json`, `weights.npz`, `calibration.json`, `metrics.csv`) baseline ML predictors.
- `notebooks/`: Original `Adaptive_LLM_Batching_GPU_Evaluation.ipynb` plus `01_Output_Length_Prediction.ipynb`, `02_Hardware_Latency_Prediction.ipynb`, `03_Adaptive_Scheduler_Evaluation.ipynb`.
- `docker/`: `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `nginx.conf`.
- `docs/`: Full technical & research documentation (`REPOSITORY_AUDIT.md`, `LITERATURE_SURVEY.md`, `RESEARCH_NOVELTY.md`, `ARCHITECTURE_V2.md`, `HARP_BATCH_ALGORITHM.md`, `BENCHMARK_RESULTS_V2.md`, `DEPLOYMENT.md`, `DEMO_GUIDE.md`, `IMPLEMENTATION_REPORT.md`).
