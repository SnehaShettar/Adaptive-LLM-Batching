# Model Training & Artifact Integration Guide

## 1. Training Workflows

1. **Local Dataset & Baseline Training:**
   ```bash
   .venv/bin/python datasets/build_datasets.py
   ```
   Generates:
   - `datasets/output_length/output_length_dataset.csv` (hash-grouped deduplicated `train`/`val`/`calibration`/`test` splits)
   - `datasets/step_latency/step_latency_measured.csv` (real instrumented PyTorch measurements)
   - `datasets/workloads/burstgpt_style_trace.csv`
   - Validated baseline artifacts `models/output_length/tfidf_ridge_v2` and `models/step_latency/residual_ridge_v2`

2. **Google Colab Training Notebooks:**
   - `notebooks/01_Output_Length_Prediction.ipynb`: Compares EMA, Global/Task Median, Ridge, TF-IDF+Ridge, Random Forest, and multi-head semantic encoder (Huber + monotonic quantile pinball + pairwise margin ranking) with conformal calibration.
   - `notebooks/02_Hardware_Latency_Prediction.ipynb`: Profiles GPU prefill/decode execution, fits log-ratio residual models, and evaluates cross-hardware transfer (`analytical_only`, `head_only`, `full_retrain`).
   - `notebooks/03_Adaptive_Scheduler_Evaluation.ipynb`: Executes policy sweeps and HARP-Batch ablations.

## 2. Importing & Activating Artifacts

Only safe JSON, `.npz` (`allow_pickle=False`), and `.safetensors` artifacts are accepted by `adaptbatch.registry.validate_artifact_dir`.

- **Via CLI:**
  ```bash
  .venv/bin/python -m adaptbatch.cli import-model --path models/output_length/tfidf_ridge_v2 --activate
  ```
- **Via API / Model Laboratory UI:**
  `POST /api/v1/registry/import` with `{"path": "models/output_length/tfidf_ridge_v2", "activate": true}`
  or click **Activate** / **Rollback** directly in the **Model Laboratory** page.

When no artifact is active, the platform cleanly uses `ema-v1-fallback` and `roofline-analytical-v1` and marks `fallback_active: true` in the header and Model Laboratory.
