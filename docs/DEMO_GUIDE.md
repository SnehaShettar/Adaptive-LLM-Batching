# ATLAS — Live Demo & Viva Review Guide

**ATLAS** (*Adaptive Token-aware LLM Allocation and Scheduling*)  
**Core Algorithm:** **HARP-Batch** (*Hardware-Aware Risk-Adaptive Predictive Batching*)

---

## 1. Is This a Simulation or Real Live Adaptive LLM Scheduling?

**It has BOTH — clearly separated and labeled at all times:**

1. **Real Live Wall-Clock Scheduling (`LIVE WALL-CLOCK INFERENCE`):**
   - When you submit prompts in the **Live Inference Playground** (`/playground`) or via `adaptbatch.cli bench-concurrent`, **there is zero simulation**.
   - Real prompts are tokenized, `kaggle_multi_tfidf_ridge_v2` predicts `[q10, q50, q90]` output lengths, `HARPBatchScheduler` evaluates candidate token budgets and KV block allocations every iteration, and `PagedGPT2Adapter` runs real PyTorch matrix multiplications and attention over `BlockManager` KV blocks in real wall-clock time while streaming generated tokens back via SSE.
2. **Measured Trace Replay (`MEASURED TRACE REPLAY`):**
   - Runs real PyTorch/CUDA forward passes (`TorchExecutor`) over deterministic Poisson arrival traces (e.g. `results/v2_gpu_t4_gpt2_r30.csv` on NVIDIA Tesla T4).
3. **Discrete-Event Simulation (`DISCRETE-EVENT SIMULATION`):**
   - Runs the analytical/residual roofline cost model (`SimExecutor`) for 300-second A100 + Llama-2-7B load sweeps and ablations in minutes on a laptop.

---

## 2. Step-by-Step Review Script (10 Minutes)

1. **Start the Live Stack:**
   ```bash
   # Terminal 1
   ADAPTBATCH_MODEL_ID=distilgpt2 ADAPTBATCH_SCHEDULER=harp \
     .venv/bin/python -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000
   # Terminal 2
   cd frontend && npm run dev
   ```
   Open **http://127.0.0.1:5173**. Point out the top bar showing `MODE: LIVE WALL-CLOCK INFERENCE`, `Policy: harp`, `Model: distilgpt2`, and `Predictor: kaggle_multi_tfidf_ridge_v2@2.0.0`, plus the **Cool White Grid / Pastel Pop** glassmorphic themes.

2. **Overview (`/`):** Explain live KPIs (active/waiting/completed requests, tok/s, SLO goodput, P99 TTFT/TPOT/ITL, KV utilization) and the live step-latency & dynamic-budget charts.

3. **Live Inference Playground (`/playground`):** Click **Send 4 Concurrent Requests** (`chat`, `code`, `summarize`, `chat` with priorities) or stream a prompt. Show real generated tokens, per-request `[q10–q90]` length predictions, and actual TTFT/TPOT.

4. **Live Scheduler (`/scheduler`):** Show waiting vs. running queues, aging boosts, and per-iteration scheduling explanations (`HARP[latency]` / `HARP[harp_balanced]` / `HARP[kv_protect]`).

5. **Adaptive Batching (`/adaptive-batching`):** Explain how HARP-Batch evaluates bounded candidate token budgets every iteration, balances compute time vs. memory time around the roofline knee, and picks the lowest multi-objective cost (`TTFT risk + TPOT risk + KV pressure + preemption risk - progress - aging fairness`).

6. **KV-Cache Explorer (`/kv-cache`):** Show the 256-block grid, block tables per request, adaptive quantile reservation (`reserved_blocks`), and preemption count.

7. **Model Laboratory (`/models`) & Training (`/training`):** Show the 12-model Kaggle T4 comparison (`EMA` Spearman `0.291` -> `TF-IDF+Ridge` `0.577` -> `MiniLM` `0.722` -> `DistilBERT` `0.742`) and T4 CUDA residual latency reduction (`74.28%` analytical MAPE -> `10.10%` residual MAPE).

8. **Dataset Explorer (`/datasets`):** Show the curated output-length schema, real T4 `step_latency_measured.csv`, and BurstGPT-style arrival trace.

9. **Benchmarking (`/benchmarking`) & Performance Comparison (`/comparison`):** Show `v2_gpu_t4_gpt2_r30` (`harp` cutting P99 TTFT by 30% vs v1 `adaptive`: `0.130s` vs `0.186s` on real Tesla T4 CUDA!) alongside historical v1 simulation sweeps.

10. **Hardware Profiler (`/profiler`), Optimization Agent (`/agent`), Research (`/research`), Live Logs (`/logs`), Settings (`/settings`):** Run a quick agent drift analysis (approval-gated, zero overhead on scheduling loop) and inspect the unified event stream (`REQUEST_RECEIVED` -> `BATCH_SELECTED` -> `TOKEN_GENERATED` -> `REQUEST_COMPLETED`).
