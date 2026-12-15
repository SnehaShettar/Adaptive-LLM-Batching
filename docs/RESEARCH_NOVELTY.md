# Research Novelty & Scientific Hypotheses — HARP-Batch

## 1. Academic Framing

**Proposed Title:** *Adaptive LLM Batching and Request Scheduling Using Hardware-Aware Predictive Learning and Dynamic Token Budget Optimization*  
**Algorithm:** **HARP-Batch** (*Hardware-Aware Risk-Adaptive Predictive Batching*)  
**Platform:** **AdaptiveBatch Studio** (extending `Adaptive-LLM-Batching` v1)

---

## 2. Motivating Empirical Gap from Version 1

Version 1 demonstrated strong simulation gains on A100 + Llama-2-7B (`99.0%` vs `39.5%` SLO at 4.5 req/s), but archived real Tesla T4 + GPT-2 GPU benchmarks revealed two concrete weaknesses:

1. **Light/Moderate Load Over-Chunking (`results/gpu_combined_results.csv`, 30 req/s):**
   - `continuous`: `1242.53 tok/s`, P99 TTFT `28.66 ms`, P99 TPOT `20.72 ms`.
   - `adaptive` (v1): `1241.85 tok/s`, P99 TTFT `169.64 ms`, P99 TPOT `24.81 ms`.
2. **Constrained Memory Pressure (`results/gpu_full_300_requests.csv`, 300 reqs):**
   - `continuous`: `1630.39 tok/s`, `100%` SLO attainment, `0.647 s` P99 TTFT, `6` preemptions.
   - `adaptive` (v1): `1425.35 tok/s`, `67.67%` SLO attainment, `4.326 s` P99 TTFT, `2` preemptions.

Root causes diagnosed in v1:
- **Blind prompt prediction:** `OutputLengthPredictor` uses only a per-task EMA (`alpha=0.05`), unaware of prompt text, prompt token length, or prediction uncertainty.
- **Unmodeled step-latency nonlinearity:** `CostModel` + scalar EMA `correction` misses batch-size and context-dependent gather/launch overheads on real PyTorch execution.
- **Static heuristic KV reserve:** Fixed `10%` of predicted growth ignores prediction uncertainty, preemption history, and current KV headroom.
- **Single-point binary search:** Searching exclusively for `compute <= memory` ignores candidate-level TTFT/TPOT violation risk and fairness across queued requests.

---

## 3. Core Hypotheses Under Investigation

- **H1 (Semantic + Uncertainty Output Prediction):** A lightweight prompt-aware predictor producing calibrated quantiles `(q10, q50, q90)` and relative length ranks improves SJF prioritization and reduces head-of-line blocking compared to task-only EMA, with sub-millisecond amortized overhead via caching.
- **H2 (Roofline-Residual Latency Modeling):** Modeling `t_step = t_roofline(batch) * exp(clip(r_theta(x)))` achieves lower step-time prediction error (MAE/MAPE) and better cross-hardware transferability than either pure analytical rooflines or black-box regressors alone.
- **H3 (Risk-Aware Adaptive KV Reservation):** Reserving KV blocks proportional to calibrated upper-quantile growth modulated by preemption rate and utilization reduces thrashing/recomputation without starving admission under normal load.
- **H4 (Multi-Objective Bounded Candidate Selection):** Scoring a small bounded set of candidate prefill budgets (including knee, latency-slack, and full-prefill candidates) against TTFT risk, TPOT risk, KV pressure, preemption cost, and aging fairness improves P99 TTFT and SLO goodput over v1 `adaptive` while retaining throughput parity.

---

## 4. Scientific Guardrails

- **No fabricated claims:** If an ablation shows a component hurts or has negligible effect on a specific hardware/model regime (e.g., tiny GPT-2 on CPU vs 7B on A100), we report that finding honestly.
- **Strict baseline preservation:** All 5 original policies (`static`, `dynamic`, `continuous`, `chunked`, `adaptive`) remain unchanged; HARP-Batch is registered separately as `harp`.
- **Execution mode separation:** Live wall-clock inference, measured virtual-clock trace replay, and analytical discrete-event simulation are never mixed in tables or UI without explicit provenance tags.
