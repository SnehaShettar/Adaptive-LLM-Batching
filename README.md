# ATLAS V3 | Adaptive LLM batching

ATLAS runs a language model and decides how to share each inference step between new prompts and ongoing responses. The dashboard shows the queue, token budgets, KV cache and latency as requests run.

**Team 1, Project 14**
Bhoomi Bankapur (110), Sanket Y U (103) and Sneha Shettar (131)

[macOS setup](#macos) · [Windows PowerShell](#windows-powershell) · [Windows Command Prompt](#windows-command-prompt) · [Dashboard](#dashboard) · [Troubleshooting](#troubleshooting)

## Quick start

**Just viewing results?** Open [frontend/public/atlas-v3.html](frontend/public/atlas-v3.html) from your local copy in a browser. It shows recorded experiments without Python, Node.js or a GPU. For live inference, follow the steps below.

**Prerequisites** — Git, 64-bit Python (3.11 or 3.12 recommended), Node.js 22 and npm. The first DistilGPT-2 run downloads model files. To check the pipeline without a model download, replace `distilgpt2` with `tiny-random`. Its random weights are only useful for testing.

If you already have the repository, open a terminal at its root, where `requirements-v2.txt` lives. Otherwise, run these commands once in any of the shells below.

```sh
git clone https://github.com/SnehaShettar/Adaptive-LLM-Batching.git
cd Adaptive-LLM-Batching
```

Choose **one** setup below. Keep the backend running in terminal 1 and start the dashboard in terminal 2. You can skip the installation steps on subsequent runs unless dependencies change. The commands use the virtual environment directly, so activation is optional.

### macOS

Use Terminal with zsh or bash. On Apple Silicon the default paged GPT-2 adapter uses the CPU. This is expected even when PyTorch detects MPS.

**Install once**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-v2.txt
```

**Start the backend in terminal 1**

```bash
export ADAPTBATCH_MODEL_ID=distilgpt2
export ADAPTBATCH_SCHEDULER=harp
.venv/bin/python -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000
```

### Windows PowerShell

Use 64-bit PowerShell. If the Python launcher is missing, use the [Windows Python fallback](#windows-python-fallback).

**Install once**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
```

**Start the backend in terminal 1**

```powershell
$env:ADAPTBATCH_MODEL_ID = "distilgpt2"
$env:ADAPTBATCH_SCHEDULER = "harp"
.\.venv\Scripts\python.exe -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000
```

### Windows Command Prompt

Use Command Prompt or the Visual Studio **x64 Developer Command Prompt**. Change to the repository root first.

**Install once**

```bat
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-v2.txt
```

**Start the backend in terminal 1**

```bat
set "ADAPTBATCH_MODEL_ID=distilgpt2"
set "ADAPTBATCH_SCHEDULER=harp"
.venv\Scripts\python.exe -m uvicorn services.gateway.app:app --host 127.0.0.1 --port 8000
```

### Dashboard

Open **terminal 2** in the same repository root. Run `npm ci` on first setup or after a lockfile change. On Windows use `npm.cmd` in place of `npm` if PowerShell blocks npm.ps1.

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open [ATLAS](http://127.0.0.1:5173/) or the local URL Vite prints. The dashboard forwards API calls to port 8000. In **Inference Playground**, set the output limit to 32 and select **Send 4 Concurrent Requests**. Watch **Adaptive Scheduler** and **KV-Cache Explorer** during generation. Cache usage can return to zero after all requests finish.

**Check the live backend** by opening these links in your browser on the same computer.

| URL | What to look for |
| --- | --- |
| [Health](http://127.0.0.1:8000/health) | `"status":"ok"` and `"worker_running":true` |
| [Readiness](http://127.0.0.1:8000/ready) | `"ready":true`, model ID and scheduler |
| [Live status](http://127.0.0.1:8000/api/v1/status) | Device, data type, predictor, request counts and latest scheduling decision |

Press **Ctrl+C** in each terminal to stop both services. To restart, run the backend block for your shell and the dashboard block without `npm ci`.

### Optional NVIDIA GPU on Windows

The CPU demo works without CUDA. For GPU inference, check the driver and the PyTorch installation from the repository root in PowerShell or Command Prompt.

```bat
nvidia-smi
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch', torch.__version__, 'CUDA build', torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

If the driver detects the GPU but PyTorch reports CPU only, use the [PyTorch installer selector](https://pytorch.org/get-started/locally/) for Windows, Pip, Python and a supported CUDA build. Run the selected install command with `.\.venv\Scripts\python.exe -m pip` in place of `pip` or `pip3`. Recheck PyTorch, restart the backend and confirm `"device":"cuda"` in live status. The presence of `nvcc` alone does not confirm GPU execution.

### Windows Python fallback

If Windows opens the Microsoft Store or cannot find Python, run `py -0p` to list interpreters when the launcher is available. Use a real 64-bit Python executable to create the environment. For example, if Anaconda is installed under your user folder, use the matching line below instead of `py -3 -m venv .venv`, then continue with the pip commands.

**PowerShell**

```powershell
& "$env:USERPROFILE\anaconda3\python.exe" -m venv .venv
```

**Command Prompt**

```bat
"%USERPROFILE%\anaconda3\python.exe" -m venv .venv
```

## Tests and command-line examples

Run Python commands from the repository root. The examples below use `python` after activation. If activation is unavailable, replace `python` with the explicit interpreter path in the table.

| Shell | Activate in the current terminal | Explicit interpreter |
| --- | --- | --- |
| macOS zsh or bash | `source .venv/bin/activate` | `.venv/bin/python` |
| PowerShell | `.\.venv\Scripts\Activate.ps1` | `.\.venv\Scripts\python.exe` |
| Command Prompt | `.venv\Scripts\activate.bat` | `.venv\Scripts\python.exe` |

```sh
python -m pytest -q
python -m adaptbatch.cli simulate --scheduler adaptive --rate 4.5
python -m adaptbatch.cli compare --rate 4.5
python -m adaptbatch.cli bench-concurrent --model distilgpt2 --scheduler harp --count 4 --max-tokens 16
python -m adaptbatch.cli profile-hw --model tiny-random --reps 3
```

Optional model import changes the active predictor. Run it only when you want to switch predictors.

```sh
python -m adaptbatch.cli import-model --path models/output_length/tfidf_ridge_v2 --activate
```

For frontend checks, run these commands from the `frontend` directory after installing dependencies.

```sh
npm test -- --no-file-parallelism
npm run build
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Dashboard disconnected or proxy error | Open the health link first. Check that the backend finished loading and is listening on port 8000. |
| `/api/info` returns 404 | ATLAS uses `/api/v1/status`. Check the browser Network panel’s Initiator column to identify any other client polling the old URL. |
| Cannot import `services` or `adaptbatch` | Run the backend from the repository root using the interpreter for your OS. |
| Model download fails | Check connectivity or use `tiny-random` for a smoke test. |
| Moving between Windows and macOS | Create a separate virtual environment and install frontend dependencies on each computer. Do not copy `.venv` or `node_modules` across platforms. |

## Recorded experiments

[GPU experiment report](docs/RTX_4500_V3.md) · [Recorded runs](results/v3/runs)

V3 includes 126 RTX 4500 Ada scheduler replays, 36 fixed-batch Qwen trials, DistilBERT evaluation and a calibration recheck. The live defaults exclude the unstable RTX calibration. In the app, go to **Benchmarking → Performance Comparison** to view recorded results.

## Scheduling policies

HARP-Batch stands for Hardware-Aware Risk-Adaptive Predictive Batching.

| Policy | Summary | Reference |
|---|---|---|
| `static` | Wait for a full batch, run padded to completion | Naive `model.generate()` |
| `dynamic` | Batch full or `max_wait` timeout, run to completion | Triton / TF-Serving style |
| `continuous` | Iteration-level prefill-first FCFS | Orca (OSDI'22), vLLM v0 |
| `chunked` | Decode-first + fixed `token_budget` chunked prefill | Sarathi-Serve (OSDI'24) |
| `adaptive` (v1) | Roofline-knee binary search, SJF+aging, per-task EMA, 10% KV reserve | Version 1 baseline |
| **`harp`** (v2) | **HARP-Batch**: Roofline + learned residual latency, semantic/quantile output prediction, adaptive quantile KV reserve, side-effect-free multi-objective candidate search | Version 2 contribution (`adaptbatch/schedulers/harp.py`) |
| `rl` (exp.) | Bounded-action RL budget multiplier over HARP safety constraints | Experimental extension (`adaptbatch/schedulers/rl_policy.py`) |

## Repository layout

- `adaptbatch/`: Core request, workload, paged `BlockManager`, `CostModel` + `ResidualLatencyModel`, `OutputLengthPredictor` + V2 predictor suite, virtual-clock `engine.py`, `schedulers/` (`static`, `continuous`, `chunked`, `adaptive`, `harp`, `rl`), `gpu/` PyTorch paged engine & profiler, `live/` wall-clock async serving engine & adapters (`PagedGPT2Adapter`, `HFTransformersAdapter`), and `registry/` safe artifact validation.
- `services/`: Modular microservices (`gateway`, `telemetry`, `model_service`, `benchmark_service`, `agent`, `common/storage.py`).
- `frontend/`: **ATLAS** (React, TypeScript, Vite, Tailwind CSS, Recharts, TanStack Query, 15 full routes).
- `datasets/`: Versioned prompt-length, measured step-latency, and BurstGPT-style arrival datasets (`datasets/build_datasets.py`, `datasets/manifest.json`).
- `models/`: Safe-serialized (`manifest.json`, `weights.npz`, `calibration.json`, `metrics.csv`) baseline ML predictors.
- `notebooks/`: Original `Adaptive_LLM_Batching_GPU_Evaluation.ipynb` plus `01_Output_Length_Prediction.ipynb`, `02_Hardware_Latency_Prediction.ipynb`, `03_Adaptive_Scheduler_Evaluation.ipynb`.
- `docker/`: `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `nginx.conf`.
- `docs/`: Full technical & research documentation (`REPOSITORY_AUDIT.md`, `LITERATURE_SURVEY.md`, `RESEARCH_NOVELTY.md`, `ARCHITECTURE_V2.md`, `HARP_BATCH_ALGORITHM.md`, `BENCHMARK_RESULTS_V2.md`, `DEPLOYMENT.md`, `DEMO_GUIDE.md`, `IMPLEMENTATION_REPORT.md`).
