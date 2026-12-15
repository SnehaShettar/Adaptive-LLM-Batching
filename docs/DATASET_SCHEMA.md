# Dataset Schema & Provenance (`datasets/`)

Versioned datasets follow strict separation between prompt-response length datasets, real-hardware step-latency profiling datasets, and arrival/trace workloads.

## 1. Dataset A: Output-Length Prediction (`datasets/output_length/`)

- **Format:** Parquet and/or CSV + `manifest.json`
- **Columns:**
  - `sample_id` (str): unique identifier
  - `prompt_hash` (str): SHA-256 of normalized prompt text (used for grouped deduplicated train/val/cal/test splitting — prevents prompt leakage)
  - `prompt_text` (str)
  - `prompt_tokens` (int): tokenized count under `target_tokenizer`
  - `task` (str): e.g., `chat`, `summarize`, `code`, `reasoning`
  - `target_model` (str): model that generated the response (distinguishes historical external responses vs our target model outputs)
  - `response_tokens` (int): uncensored generated token length
  - `hit_max_tokens` (bool): `true` if truncated by `max_new_tokens` (excluded or right-censored during uncensored length training)
  - `temperature` (float), `top_p` (float), `max_new_tokens` (int)
  - `source_dataset` (str): e.g., `lmsys-chat-1m`, `wildchat`, `dolly-15k`, `oasst1`, `local_gpt2_measured`
  - `license` (str)
  - `split` (str): `train | val | calibration | test`

## 2. Dataset B: Hardware Step-Latency Prediction (`datasets/step_latency/`)

- **Format:** Parquet and/or CSV + `manifest.json`
- **Provenance Rule:** Labels must come exclusively from instrumented `TorchExecutor` / real hardware execution (never fabricated simulation labels).
- **Columns:**
  - `experiment_id` (str), `step_id` (int)
  - `hardware_id` (str): e.g., `Tesla T4`, `Apple M3`, `cpu`
  - `model_id` (str), `precision` (str): `fp16 | bf16 | fp32`
  - `prefill_tokens` (int), `decode_tokens` (int), `active_seqs` (int)
  - `mean_ctx_len` (float), `max_ctx_len` (int), `total_cached_tokens` (int), `kv_util` (float)
  - `analytical_pred_s` (float): roofline model prediction before residual
  - `measured_step_s` (float): synchronized execution latency (seconds)
  - `end_to_end_step_s` (float): includes batch-building Python overhead
  - `memory_used_mb` (float)
  - `measurement_provenance` (str): `torch_cuda_sync | torch_mps_sync | torch_cpu_perf_counter`

## 3. Dataset C: Workload Evaluation Traces (`datasets/workloads/`)

- **Format:** CSV/JSONL + `manifest.json`
- **Sources:** Synthetic Poisson, Gamma bursty, and BurstGPT-style diurnal/bursty arrival & length traces.
- **Note:** Public traces supply arrival timestamps (`arrival_s`), `prompt_tokens`, and `output_tokens` only — never hardware step-latency ground truth.
