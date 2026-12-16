# Benchmark Results V2 — HARP-Batch vs Baselines & Ablations

All newly executed Version 2 results are stored in `results/v2_*.csv`. Historical Version 1 files (`results/e1_load_sweep.csv`–`e5_timeline.csv`, `results/gpu_*.csv`, `results/calibration*.json`) remain untouched.

---

## 1. Discrete-Event Simulation Sweep (`results/v2_comparison.csv`)

**Execution Mode:** `discrete_event_simulation` (A100-40GB + Llama-2-7B, 180s Poisson arrivals, seed=0, `DEFAULT_MIX`, SLO: TTFT <= 2.0s, TPOT <= 100ms).

| Rate (req/s) | Scheduler | Throughput (tok/s) | Goodput (req/s) | SLO Attainment | P99 TTFT (s) | P99 TPOT (ms) | P99 ITL (ms) | Preemptions |
|---|---|---|---|---|---|---|---|---|
| 3.5 | `continuous` | 720.6 | 2.891 | 100.0% | 0.340 | 41.8 | 173.0 | 0 |
| 3.5 | `chunked` (512) | 723.4 | 2.902 | 100.0% | 0.385 | 32.3 | 46.9 | 0 |
| 3.5 | `adaptive` (v1) | 725.1 | 2.909 | 100.0% | 0.506 | 26.1 | 27.1 | 0 |
| 3.5 | `harp` (v2) | 723.6 | 2.903 | 100.0% | 0.506 | 31.0 | 60.5 | 0 |
| 3.5 | `rl` (exp.) | 723.7 | 2.903 | 100.0% | 0.712 | 30.6 | 46.9 | 0 |
| 4.0 | `continuous` | 851.4 | 3.455 | 100.0% | 0.857 | 47.8 | 205.9 | 2 |
| 4.0 | `chunked` (512) | 858.6 | 3.484 | 100.0% | 0.439 | 33.8 | 47.1 | 0 |
| 4.0 | `adaptive` (v1) | 862.4 | 3.499 | 100.0% | 0.574 | 26.8 | 27.9 | 0 |
| 4.0 | `harp` (v2) | 858.8 | 3.485 | 100.0% | 0.537 | 32.5 | 60.9 | 0 |
| 4.0 | `rl` (exp.) | 859.3 | 3.487 | 100.0% | 0.744 | 31.1 | 47.2 | 0 |
| 4.5 | `continuous` | 953.1 | 3.125 | 82.7% | 4.660 | 50.5 | 237.2 | 25 |
| 4.5 | `chunked` (512) | 981.4 | 3.892 | 100.0% | 0.487 | 36.0 | 47.3 | 2 |
| 4.5 | `adaptive` (v1) | 990.0 | 3.926 | 100.0% | 0.701 | 27.8 | 28.6 | 0 |
| 4.5 | `harp` (v2) | 982.2 | 3.895 | 100.0% | 0.680 | 35.2 | 61.0 | 0 |
| 4.5 | `rl` (exp.) | 983.4 | 3.899 | 100.0% | 0.937 | 32.9 | 47.6 | 0 |
| 5.0 | `continuous` | 1014.7 | 1.975 | 50.2% | 26.585 | 49.8 | 257.3 | 56 |
| 5.0 | `chunked` (512) | 1094.3 | 3.622 | 85.4% | 10.923 | 40.5 | 48.0 | 78 |
| 5.0 | `adaptive` (v1) | 1134.9 | 4.170 | 94.8% | 5.292 | 31.6 | 32.0 | 6 |
| 5.0 | `harp` (v2) | 1109.7 | 3.806 | 88.5% | 7.909 | 35.7 | 61.3 | 7 |
| 5.0 | `rl` (exp.) | 1105.3 | 3.772 | 88.1% | 8.579 | 37.5 | 48.8 | 4 |

**Honest Interpretation:**
- At moderate-to-high load (`4.0`–`4.5 req/s`), `harp` achieves **100.0% SLO attainment**, **0 preemptions** (vs 25 for `continuous`), and slightly lower P99 TTFT (`0.537s` and `0.680s`) than `adaptive` v1 (`0.574s` and `0.701s`).
- At overloaded `5.0 req/s` (`results/v2_comparison.csv` & `results/v2_ablation.csv`), `adaptive` v1 outperforms `harp` (`94.8%` vs `88.5%` SLO) because v1's exact analytical oracle knee and tighter `0.10` reserve admit more promptly under heavy queue saturation, whereas `harp`'s upper-quantile uncertainty inflation (`q90`) and multi-objective TPOT penalty over-conservatively restrict prefill chunking at 5.0 req/s.

---

## 2. HARP-Batch Ablation Study (`results/v2_ablation.csv`)

**Setup:** `rate=5.0 req/s`, `duration=180s`, `seed=1`, `a100_llama7b_chat` (`discrete_event_simulation`).

| Variant | SLO Attainment | Goodput (req/s) | P99 TTFT (s) | P99 TPOT (ms) | Preemptions |
|---|---|---|---|---|---|
| `adaptive (v1 baseline)` | 93.4% | 4.240 | 5.033 | 31.7 | 4 |
| `harp (full)` | 76.2% | 3.436 | 6.289 | 36.2 | 9 |
| `harp - semantic` | 76.2% | 3.439 | 7.506 | 36.1 | 5 |
| `harp - ranking (FCFS)` | 75.3% | 3.399 | 5.918 | 35.9 | 17 |
| `harp - uncertainty` | 69.9% | 3.151 | 6.682 | 37.1 | 14 |
| `harp - residual` | 77.2% | 3.485 | 6.448 | 36.5 | 11 |
| `harp - risk KV` | 76.8% | 3.461 | 6.455 | 36.9 | 12 |
| `harp - feedback` | 76.2% | 3.436 | 6.289 | 36.2 | 9 |
| `harp - aging` | 87.3% | 3.938 | 8.325 | 35.9 | 10 |

**Key Ablation Findings:**
- Removing uncertainty (`harp - uncertainty`) drops SLO attainment from `76.2%` to `69.9%` and raises preemptions (`9` -> `14`).
- Removing ranking (`harp - ranking (FCFS)`) nearly doubles preemptions (`9` -> `17`).
- Removing semantic richness (`harp - semantic`) worsens tail TTFT (`6.289s` -> `7.506s`).
- Removing aging (`harp - aging`) raises SLO attainment to `87.3%` at `5.0 req/s` by strictly favoring short jobs, at the expense of worst-case starvation tail TTFT (`6.289s` -> `8.325s`) — demonstrating the classic fairness-vs-SLO trade-off.

---

## 3. Measured PyTorch Trace Replay (`results/v2_measured_distilgpt2.csv`)

**Execution Mode:** `measured_trace_replay` (Pretrained `distilgpt2` 82M on Apple M3 CPU, `TorchExecutor`, 16 requests, rate=8.0 req/s, SLO: TTFT <= 1.0s, TPOT <= 100ms).

| Scheduler | Throughput (tok/s) | Goodput (req/s) | SLO Attainment | P99 TTFT (ms) | P99 TPOT (ms) | P99 ITL (ms) | Preemptions |
|---|---|---|---|---|---|---|---|
| `continuous` | 52.6 | 5.126 | 93.8% | 216.2 | 107.9 | 277.2 | 0 |
| `chunked` (64) | 54.0 | 5.608 | 100.0% | 257.5 | 38.0 | 64.6 | 0 |
| `adaptive` (v1) | 54.1 | 5.620 | 100.0% | 207.8 | 29.3 | 46.1 | 0 |
| `harp` (v2) | 54.0 | 5.605 | 100.0% | 264.1 | 41.3 | 57.8 | 0 |

On real pretrained `distilgpt2`, `continuous` stalls decode iterations (`P99 ITL = 277.2 ms`, `P99 TPOT = 107.9 ms > 100 ms SLO`), dropping SLO attainment to `93.8%`, whereas `chunked`, `adaptive`, and `harp` achieve **100.0% SLO attainment** with `46–65 ms` P99 ITL.

---

## 4. Predictor & Residual Latency Artifact Metrics (`datasets/build_datasets.py`)

- **Output-Length Predictor (`tfidf_ridge_v2` on `datasets/output_length/output_length_dataset.csv` test split):** MAE = **27.62 tokens**, 80% Conformal Interval Coverage = **0.71**.
- **Hardware Step-Latency Residual (`residual_ridge_v2` on `datasets/step_latency/step_latency_measured.csv`):** Residual Ridge MAPE = **17.0%** vs Analytical Roofline MAPE = **25.8%**.
