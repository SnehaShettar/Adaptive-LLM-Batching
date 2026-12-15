# Model Artifact Contract (`models/`)

All trained prediction models imported into **AdaptiveBatch Studio** must conform to this contract. Untrusted `pickle` or `joblib` files are **rejected** by the registry; only JSON parameter bundles, NumPy `.npz` arrays (`allow_pickle=False`), and `safetensors` weights are permitted.

## 1. Directory Layout

```text
models/
  output_length/
    <model_id>/
      manifest.json
      weights.safetensors   # or weights.npz / linear_params.json
      tokenizer/            # optional HF tokenizer config for encoder models
      calibration.json
      metrics.csv
  step_latency/
    <model_id>/
      manifest.json
      weights.npz           # or residual_params.json
      calibration.json
      metrics.csv
```

## 2. Required `manifest.json` Fields

```json
{
  "schema_version": "2.0.0",
  "artifact_type": "output_length | step_latency",
  "model_id": "string-unique-id",
  "model_family": "ema | ridge | tfidf_ridge | rf | minilm_head | distilbert_multihead | residual_linear | residual_mlp | residual_gbdt",
  "version": "2.0.0",
  "serialization": "json | npz | safetensors",
  "feature_names": ["prompt_len", "task_id", "..."],
  "target_definition": "log1p_output_tokens | log_latency_ratio",
  "target_inference_model": "gpt2 | distilgpt2 | Qwen/Qwen2.5-0.5B-Instruct | universal",
  "tokenizer_name": "gpt2 | sentence-transformers/all-MiniLM-L6-v2 | none",
  "hardware_target": "Tesla T4 | A100-40GB | Apple M3 | cpu | universal",
  "dataset_version": "v2.0.0",
  "created_at": "2026-12-15T00:00:00Z",
  "dependencies": {"numpy": ">=1.24"},
  "evaluation_metrics": {"mae": 0.0, "spearman": 0.0},
  "calibration_ref": "calibration.json"
}
```

## 3. Validation Rules (`adaptbatch/registry/validator.py`)

1. Reject path traversal or non-JSON/NPZ/safetensors weight files (`.pkl`, `.joblib`, `.pt` pickle files refused by default).
2. Verify `schema_version` starts with `"2."`.
3. Verify `artifact_type` in `{"output_length", "step_latency"}`.
4. Verify `feature_names` non-empty list of strings, and `target_definition` matches expected artifact type.
5. Verify `calibration.json` parses cleanly and contains non-negative conformal quantile offsets (`q_low_offset`, `q_high_offset`) or latency clamp bounds (`min_factor`, `max_factor`).
6. Verify compatibility with active inference model / tokenizer when `target_inference_model != "universal"`.
7. When no validated artifact is active, the platform automatically falls back to `EMAOutputPredictor` and analytical `CostModel` and marks `fallback_active: true` in API responses and UI headers.
