# Deployment Guide

## 1. Native Local Development (CPU / Apple Silicon / CUDA)

```bash
# 1. Python environment
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install -r requirements-v2.txt

# 2. Build datasets & baseline artifacts (optional, already generated in repo)
.venv/bin/python datasets/build_datasets.py

# 3. Start backend API Gateway + Serving Worker
ADAPTBATCH_MODEL_ID=distilgpt2 ADAPTBATCH_SCHEDULER=harp \
  .venv/bin/python -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000

# 4. In a second terminal, start AdaptiveBatch Studio frontend
cd frontend && npm install && npm run dev
```

Open `http://127.0.0.1:5173`.
For ultra-fast zero-download smoke runs, set `ADAPTBATCH_MODEL_ID=tiny-random`.

## 2. Docker Compose Profiles

- **Development profile (`dev`):**
  ```bash
  docker compose -f docker/docker-compose.yml --profile dev up --build
  ```
- **NVIDIA GPU profile (`gpu-nvidia`):**
  ```bash
  docker compose -f docker/docker-compose.yml --profile gpu-nvidia up --build
  ```

## 3. Environment Variables

See `.env.example`:
- `ADAPTBATCH_MODEL_ID`: `tiny-random`, `distilgpt2`, `gpt2`, `Qwen/Qwen2.5-0.5B-Instruct`, etc.
- `ADAPTBATCH_SCHEDULER`: `static`, `dynamic`, `continuous`, `chunked`, `adaptive`, `harp`, `rl`.
- `ADAPTBATCH_NUM_BLOCKS`: KV-cache capacity in 16-token blocks.
- `DATABASE_URL`: SQLite (`sqlite:///data/local/adaptbatch.db`) or PostgreSQL URI.
- `ADAPTBATCH_API_KEY`: Optional API key protecting mutating routes (`X-API-Key` header).
