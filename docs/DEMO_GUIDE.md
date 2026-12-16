# Live Demonstration Guide

## 1. Terminal Live Concurrent Batch Demo

```bash
.venv/bin/python -m adaptbatch.cli bench-concurrent --model distilgpt2 --scheduler harp --count 4 --max-tokens 24
```

Displays real `EventBus` lifecycle transitions (`REQUEST_RECEIVED` -> `PROMPT_TOKENIZED` -> `OUTPUT_LENGTH_PREDICTED` -> `SCHEDULING_ITERATION_STARTED` -> `CANDIDATE_BUDGETS_EVALUATED` -> `KV_CACHE_CAPACITY_CHECKED` -> `BATCH_SELECTED` -> `PREFILL_EXECUTED` / `DECODE_EXECUTED` -> `TOKEN_GENERATED` -> `REQUEST_COMPLETED`) alongside per-request TTFT, TPOT, and generated token counts.

## 2. Live Web Dashboard Demo

1. Start backend (`port 8000`) and frontend (`port 5173`).
2. Inspect **Overview** to confirm `MODE: LIVE WALL-CLOCK INFERENCE`, active policy, active model, and predictor fallback status.
3. Open **Live Inference Playground** -> click **Send 4 Concurrent Requests** or stream a custom prompt.
4. Open **Live Scheduler** and **Adaptive Batching** to observe real waiting/running queues, candidate budget evaluation scores, roofline knee vs chosen budget, and measured vs predicted step latency.
5. Open **KV-Cache Explorer** to see live block table allocations and reserved blocks.
6. Open **Model Laboratory** -> activate `tfidf_ridge_v2` / `residual_ridge_v2` or roll back to EMA fallback.
7. Open **Benchmarking** and **Performance Comparison** to run new controlled comparisons and inspect archived vs v2 CSVs.
8. Open **Optimization Agent** -> click **Run Analysis** -> inspect evidence-backed recommendations and approve/rollback a configuration update.
