# Repository Audit — Adaptive LLM Batching (Baseline State)

**Audit Date:** 2026-12-15  
**Repository:** `https://github.com/SnehaShettar/Adaptive-LLM-Batching`  
**Base Commit:** `3219fa5` (`feat: add real GPU performance visualizations and reproducible evaluation notebook`)  
**Active Worktree Branch:** `adaptive_llm_batching_platform` (branched from `3219fa5`, matching `version/bhoomi` and `main`)

---

## 1. Git & Environment Verification

- Working tree was clean at commit `3219fa5`.
- Existing branches at audit time: `main`, `version/bhoomi`, `version_bhoomi`, `adaptive_llm_batching_platform`.
- Host inspection: Apple M3 (`arm64`, 8 GiB unified memory), Node.js `v20.20.2`, npm `10.8.2`, Docker available.
- Baseline Python environment: `/opt/anaconda3/bin/python` (`Python 3.12.7`) ran 20 of 21 baseline tests with 1 skipped (`tests/test_gpu_engine.py` skipped because `torch` was not installed in the system base environment).
- Project virtual environment `.venv` was created with `torch` and `transformers` installed; full baseline test suite (`tests/test_*.py`) executed and passed **24/24 tests** (`24 passed in 22.01s`).

---

## 2. Inventory of Existing Source Files

| File / Directory | Purpose & Working Functionality |
|---|---|
| `adaptbatch/request.py` | `Request` dataclass & `State` (`WAITING`, `RUNNING`, `FINISHED`); unified token accounting (`known_tokens`, `pending`, `in_prefill`, `advance`, `append_token`, `preempt`) and per-request TTFT, TPOT, E2E metrics. |
| `adaptbatch/workload.py` | Synthetic workload generator (`Poisson` and Gamma bursty inter-arrivals; log-normal prompt/output lengths across `chat`, `summarize`, `code` task profiles). |
| `adaptbatch/kv_cache.py` | `BlockManager` with LIFO free list, block tables, `can_grow`, `grow`, `free`, `check_invariants`. |
| `adaptbatch/cost_model.py` | Analytical roofline GPU cost model (`GPUSpec`, `ModelSpec`, `CostModel`) modeling `t_step = overhead + max(t_compute, t_memory)` and KV capacity calculation. |
| `adaptbatch/predictor.py` | `OutputLengthPredictor`: task-specific online EMA (`prior=200.0`, `alpha=0.05`) with global fallback. |
| `adaptbatch/engine.py` | Discrete-event serving loop (`run`) using a virtual clock (`now += step_time`) with `SimExecutor` and `StepRecord`. |
| `adaptbatch/metrics.py` | `SLO(ttft=2.0, tpot=0.10)`, `summarize()`, `by_task()`, `format_table()` computing throughput, TTFT/TPOT/ITL/E2E percentiles, SLO attainment, goodput, preemptions. |
| `adaptbatch/cli.py` | CLI supporting `simulate` and `compare` subcommands (simulation only). |
| `adaptbatch/schedulers/base.py` | `Scheduler` base class, `ScheduledItem`, `SchedulerOutput`, `_start`, `_finish`, `_preempt`. |
| `adaptbatch/schedulers/static.py` | `StaticBatchScheduler` and `DynamicBatchScheduler` (padded request-level batching to completion with up-front max-length KV reservation). |
| `adaptbatch/schedulers/continuous.py` | `ContinuousBatchScheduler` (Orca / vLLM v0 style: prefill-first FCFS, decode steps, newest-request preemption). |
| `adaptbatch/schedulers/chunked.py` | `ChunkedPrefillScheduler` (Sarathi-Serve style: decode-first + fixed `token_budget` chunked prefill). |
| `adaptbatch/schedulers/adaptive.py` | `AdaptiveScheduler`: roofline-knee binary search, latency/catch-up/throughput modes, AIMD/fixed ablation options, SJF+aging, EMA output predictor, 10% KV growth reserve, longest-remaining-work preemption, online `correction` EMA. |
| `adaptbatch/gpu/model.py` | From-scratch PyTorch `GPT2` (`Conv1D`, `Block`, `PagedKVCache`, `RaggedBatch`, `forward_dense`, `forward_ragged`, `load_hf_gpt2`, `tiny_config`, `random_model`). |
| `adaptbatch/gpu/executor.py` | `TorchExecutor` executing ragged batches on CPU or CUDA with synchronized wall-clock step timing. |
| `adaptbatch/gpu/profile.py` | GPU micro-benchmark profiler fitting effective TFLOP/s, HBM bandwidth, and step overhead to `results/calibration.json`. |
| `adaptbatch/gpu/run_real.py` | Virtual-clock trace replay runner using `TorchExecutor` on GPT-2 / `tiny-random`. |
| `benchmarks/common.py`, `run_sweep.py`, `plot_results.py` | Reproducible simulation experiments E1–E5 and matplotlib figure generation. |
| `notebooks/Adaptive_LLM_Batching_GPU_Evaluation.ipynb` | Colab Tesla T4 evaluation notebook (27 cells) producing `results/gpu_*` and `results/calibration*.json`. |
| `presentation/` | Slides (`Team1_Project14_Adaptive_Batching.pptx`), `Team1_Project14_Study_Guide.pdf`, `src/build.js`, `src/data.json`, `src/guide.py`. |
| `results/` | Archived simulation CSVs (`e1_load_sweep.csv`..`e5_timeline.csv`), GPU calibration (`calibration.json`, `calibration_raw.json`), GPU benchmark CSVs (`gpu_combined_results.csv`, `gpu_full_300_requests.csv`, `gpu_sweep/rate_*.csv`, `real_*.csv`), and PNG figures. |
| `tests/` | 5 test modules covering request/workload, KV/cost, baseline schedulers, adaptive scheduler, and PyTorch ragged/paged correctness. |

---

## 3. Baseline Test Results

Command: `.venv/bin/python -m pytest -q`

- `tests/test_request_workload.py`: passed
- `tests/test_kv_cost.py`: passed
- `tests/test_engine_baselines.py`: passed
- `tests/test_adaptive.py`: passed
- `tests/test_gpu_engine.py`: passed (verifies `forward_ragged` matches `forward_dense` within `1e-4` and batched/chunked/preempted generation matches sequential greedy decoding token-for-token across `continuous`, `chunked`, and `adaptive`).
- **Total:** `24 passed in 22.01s`.

---

## 4. Historical Results Summary (Preserved Unmodified)

1. **Simulation (`results/e1_load_sweep.csv`–`e5_timeline.csv`, `results/simulation_comparison.txt`):**
   - At 4.5 req/s (A100-40GB + Llama-2-7B): `adaptive` achieves `99.0%` SLO attainment, `4.119 req/s` goodput, `1.905 s` p99 TTFT, `32 ms` p99 ITL, `11` preemptions vs `continuous` (`39.5%` SLO, `1.464 req/s` goodput, `37.169 s` p99 TTFT, `256 ms` p99 ITL, `88` preemptions).
2. **Real Tesla T4 GPU (`results/gpu_combined_results.csv`, 60 GPT-2 requests, `calibration.json`):**
   - At 30 req/s: `continuous` gets `1242.53 tok/s` and `28.66 ms` p99 TTFT vs `adaptive` getting `1241.85 tok/s` and `169.64 ms` p99 TTFT (and `24.8 ms` p99 TPOT vs `20.7 ms`).
   - In `results/gpu_full_300_requests.csv` (300 requests, constrained KV): `continuous` gets `1630.39 tok/s`, `100%` SLO attainment, `0.647 s` p99 TTFT, `6` preemptions vs `adaptive` getting `1425.35 tok/s`, `67.67%` SLO attainment, `4.326 s` p99 TTFT, `2` preemptions.
   - **Motivation:** Under real T4 execution with small GPT-2 weights (`124M` params) and significant per-step Python/launch overhead (`7.07 ms` in `calibration.json`), the uncalibrated analytical roofline knee and EMA-only length prediction misjudge prefill headroom and over-chunk prompts, inflating TTFT compared to continuous batching.

---

## 5. Identified Limitations & Incomplete Components

1. **Output-Length Prediction:** `OutputLengthPredictor` uses only a per-task EMA (`alpha=0.05`) and ignores prompt text, prompt length, uncertainty bounds, and relative length ranking.
2. **Latency Cost Model:** `CostModel` is purely analytical with a scalar `correction` EMA; it lacks non-linear/learned residual modeling, quantile uncertainty bounds, or cross-hardware transfer calibration.
3. **Scheduling & Memory Reservation:** `AdaptiveScheduler` uses point estimates for SJF and a fixed 10% (`mem_reserve=0.1`) heuristic rather than calibrated uncertainty/quantile KV reservation or multi-objective candidate batch evaluation.
4. **Execution Engine:** `engine.py` uses a virtual clock (`now += step_time`). There is no real-time asynchronous serving loop (`asyncio`), real prompt tokenization, streaming token output, cancellation, or backpressure.
5. **Model Support:** `adaptbatch/gpu/model.py` supports only GPT-2 architecture (`GPTConfig`, `Conv1D` weights); modern models (`Qwen2.5`, `Mistral`) have no adapter.
6. **Platform & Observability:** No FastAPI gateway, model artifact registry, telemetry store, Prometheus metrics, optimization agent, interactive web dashboard, or live terminal monitor.
7. **Datasets & Training:** No curated prompt/response dataset pipeline, hardware step-latency trace dataset, or Colab ML/DL training notebooks.
