# Benchmark Results V2 — ATLAS / HARP-Batch, Kaggle Multi-Dataset & Tesla T4 GPU

All newly executed Version 2 results are stored in `results/v2_*.csv`, `results/val_comparison_all_models.csv`, and `results/test_comparison_final.csv`. Historical Version 1 files (`results/e1_load_sweep.csv`–`e5_timeline.csv`, `results/gpu_*.csv`, `results/calibration*.json`) remain untouched.

---

## 1. Multi-Dataset Output-Length Prediction (Kaggle Tesla T4 GPU)

**Training Corpus (`kaggle-multi-4datasets-v2`):** Combined 4 real public datasets (`databricks/databricks-dolly-15k`, `OpenAssistant/oasst1`, `tatsu-lab/alpaca`, `iamtarun/python_code_instructions_18k_alpaca`) tokenized with `gpt2`, deduplicated by `prompt_hash`, leak-free `70/10/10/10` (`train/val/calibration/test`) splits, uncensored (`hit_max_tokens=False`).

### Validation Comparison (`results/val_comparison_all_models.csv`)

| Model | MAE | RMSE | MedAE | Spearman | Kendall | Pinball Avg | 80% Cov | Width | Overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `EMA (v1)` | 73.01 | 118.22 | 49.75 | 0.291 | 0.230 | 22.38 | 0.446 | 112.1 | 0.0003 |
| `global_median` | 74.65 | 124.90 | 48.00 | — | — | 19.16 | 0.802 | 234.0 | 0.0247 |
| `task_median` | 71.42 | 121.81 | 41.00 | 0.299 | 0.234 | 18.66 | 0.797 | 221.5 | 0.0250 |
| `Ridge` | 69.18 | 119.46 | 36.67 | 0.425 | 0.291 | 18.18 | 0.792 | 227.9 | 0.0704 |
| `TF-IDF+Ridge` | 62.39 | 109.79 | 33.02 | 0.579 | 0.412 | 16.37 | 0.772 | 191.2 | 0.1213 |
| `RandomForest` | 64.33 | 112.51 | 35.77 | 0.515 | 0.361 | 17.27 | 0.796 | 220.8 | 0.0148 |
| `XGBoost` | 64.19 | 112.72 | 35.63 | 0.518 | 0.363 | 17.14 | 0.797 | 218.2 | 0.0024 |
| `LightGBM` | 64.27 | 112.71 | 35.53 | 0.518 | 0.363 | 17.20 | 0.796 | 217.9 | 0.0069 |
| `CatBoost` | 64.60 | 113.32 | 35.54 | 0.516 | 0.361 | 17.12 | 0.790 | 217.0 | 0.0007 |
| `Frozen MiniLM + Ridge` | 65.07 | 115.85 | 32.65 | 0.579 | 0.408 | 17.44 | 0.777 | 209.7 | 0.5000 |
| `FineTuned MiniLM` | 54.43 | 96.70 | 28.07 | 0.731 | 0.544 | 14.48 | 0.794 | 183.8 | 1.1973 |
| **`FineTuned DistilBERT`** | **52.64** | **96.30** | **26.33** | **0.752** | **0.563** | **13.64** | **0.802** | **173.9** | 3.7574 |

### Held-Out Test Evaluation (`results/test_comparison_final.csv`)

| Model | MAE | RMSE | MedAE | Spearman | Kendall | Pinball Avg | 80% Cov | Width | Overhead (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `TF-IDF+Ridge` (`kaggle_multi_tfidf_ridge_v2`) | 63.08 | 113.02 | 31.73 | 0.577 | 0.411 | 16.99 | 0.803 | 202.2 | 0.1092 |
| `FineTuned MiniLM` (`kaggle_multi_minilm_v2`) | 55.24 | 99.12 | 28.47 | 0.722 | 0.536 | 14.88 | 0.801 | 183.9 | 1.2998 |
| **`FineTuned DistilBERT`** (`kaggle_multi_distilbert_v2`) | **54.39** | **100.10** | **27.38** | **0.742** | **0.552** | **14.39** | **0.795** | **174.4** | 4.0919 |

---

## 2. Tesla T4 CUDA Step-Latency Residual Model (`models/step_latency/residual_ridge_v2`)

**Measured on Colab NVIDIA Tesla T4 (`torch_cuda_perf_counter`, `float16`, `datasets/step_latency/step_latency_measured.csv`):**
- **Analytical Roofline MAPE:** `74.28%`
- **Residual Ridge MAPE (`residual_ridge_v2`):** **`10.10%`** (7.3× reduction in step-latency prediction error).

---

## 3. Real NVIDIA Tesla T4 GPU Scheduling Comparison (`results/v2_gpu_t4_gpt2_r30.csv`)

**Execution Mode:** `measured_trace_replay` (Pretrained `gpt2` 124M `float16` on Colab Tesla T4, 60 requests, `rate=30.0 req/s`, `num_blocks=2048`, calibrated via `results/calibration_t4_v2.json`, SLO: TTFT <= 1.0s, TPOT <= 50ms).

| Scheduler | Throughput (tok/s) | Goodput (req/s) | SLO Attainment | P99 TTFT (s) | P99 TPOT (ms) | P99 ITL (ms) | Preemptions |
|---|---|---|---|---|---|---|---|
| `continuous` | 1120.0 | 7.742 | 100.0% | 0.034 | 17.7 | 32.3 | 0 |
| `chunked` (512) | 1217.4 | 8.415 | 100.0% | 0.160 | 24.3 | 67.3 | 0 |
| `adaptive` (v1) | 1109.4 | 7.669 | 100.0% | 0.186 | 24.2 | 73.3 | 0 |
| **`harp` (v2)** | **1111.2** | **7.681** | **100.0%** | **0.130** | **23.0** | **72.4** | **0** |

On real Tesla T4 `gpt2` at 30 req/s, **`harp` cuts P99 TTFT by 30%** compared to v1 `adaptive` (`0.130 s` vs `0.186 s`) while lowering P99 TPOT (`23.0 ms` vs `24.2 ms`) and sustaining 100% SLO attainment.

---

## 4. Discrete-Event Simulation Sweep (`results/v2_comparison.csv`) & Ablation (`results/v2_ablation.csv`)

*(A100-40GB + Llama-2-7B, 180s Poisson arrivals, `DEFAULT_MIX`, SLO: TTFT <= 2.0s, TPOT <= 100ms)*:
- At `4.0` and `4.5 req/s`, `harp` achieves **100.0% SLO attainment**, **0 preemptions** (vs `25` for `continuous` at `4.5 req/s`), and lower P99 TTFT (`0.537 s` and `0.680 s`) than v1 `adaptive` (`0.574 s` and `0.701 s`).
- At overloaded `5.0 req/s`, v1 `adaptive` retains higher SLO (`94.8%` vs `88.5%` for `harp`) because HARP's upper-quantile uncertainty penalty acts conservatively when memory is heavily saturated.
- Ablations (`results/v2_ablation.csv`) confirm removing uncertainty (`69.9%` vs `76.2%`) or ranking (`17` vs `9` preemptions) degrades stability, while removing aging trades fairness (`8.325 s` tail TTFT) for higher SLO count (`87.3%`).

---

## 5. Local Apple M3 CPU Measured `distilgpt2` Replay (`results/v2_measured_distilgpt2.csv`)

16 requests at `8.0 req/s` (`distilgpt2` 82M on CPU, `SLO: TTFT <= 1.0s, TPOT <= 100ms`):
- `continuous`: `52.6 tok/s`, P99 ITL `277.2 ms`, P99 TPOT `107.9 ms` → `93.8%` SLO.
- `chunked`, `adaptive`, `harp`: `54.0–54.1 tok/s`, P99 ITL `46.1–64.6 ms` → **100.0% SLO**.
