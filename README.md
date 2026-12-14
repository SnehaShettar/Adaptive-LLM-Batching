# Adaptive Batching and Request Scheduling for LLM Inference

**Team 1 · Project No. 14** — Bhoomi B, Sneha, Sanket Y U

LLM serving on a GPU is a scheduling problem. Every forward pass ("iteration") of the
model can process many requests in parallel, but requests arrive at random times, have
very different prompt and output lengths, and each one holds GPU memory (its KV cache)
for as long as it is generating. How we *group* requests into batches and *in what order*
we serve them decides throughput, latency and fairness.

This project builds and compares five schedulers on the same engine:

| Scheduler | Idea | Where it comes from |
|---|---|---|
| `static` | Wait for a full batch, run it to completion | Naive `model.generate()` serving |
| `dynamic` | Dispatch when batch is full **or** a timeout expires, run to completion | Triton / TF-Serving style |
| `continuous` | Iteration-level batching: join/leave the batch every step, FCFS, prefill-first | Orca (OSDI'22), vLLM |
| `chunked` | Continuous batching + fixed token budget per step with chunked prefill | Sarathi-Serve (OSDI'24) |
| **`adaptive`** (ours) | Chunked prefill + **feedback-controlled token budget** (AIMD on step latency) + **length-aware priority with aging** + **memory-aware admission** | This project |

Two execution back-ends share the same schedulers:

1. **Simulator** (`adaptbatch/engine.py` + `cost_model.py`) — a discrete-event simulator
   with a roofline GPU cost model (compute-bound prefill, memory-bound decode). Runs on any
   laptop; used for the large experiments.
2. **Real PyTorch engine** (`adaptbatch/gpu/`) — a from-scratch GPT-2 with a **paged KV
   cache** and batched attention over block tables. Runs on a CUDA GPU (or CPU for tests).
   It also includes a profiler that measures your GPU and calibrates the simulator.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run the unit tests
pytest -q

# one simulation
python -m adaptbatch.cli simulate --scheduler adaptive --rate 4 --duration 300

# full comparison sweep + charts (≈ 1–2 min on a laptop)
python benchmarks/run_sweep.py
python benchmarks/plot_results.py
```

## Headline results (simulated A100-40GB + Llama-2-7B)

* Load sustained at ≥ 99 % SLO: **4.5 req/s** vs 3.5 for vLLM-style continuous batching (+29 %).
* At 4.5 req/s: goodput **4.12 vs 1.46 req/s** (2.8×), p99 TTFT **1.9 s vs 37 s**,
  p99 inter-token gap **32 ms vs 256 ms**.
* No tuning: the best fixed chunk size is 256 on an A100 but 1024 on an L4;
  adaptive matches the best in both.
* Static/dynamic batching: ~140 tok/s, 5–7× below iteration-level batching.

Full tables in `docs/EXPERIMENTS.md`.

On a machine with an NVIDIA GPU (or Google Colab):

```bash
pip install torch transformers
python -m adaptbatch.gpu.profile --model gpt2 --out results/calibration.json
python -m adaptbatch.gpu.run_real --scheduler adaptive --rate 8 --num-requests 200
python -m adaptbatch.gpu.run_real --scheduler continuous --rate 8 --num-requests 200
```

## Repository layout

```
adaptbatch/
  request.py        Request life-cycle (prefill → decode → finished, preemption)
  workload.py       Poisson / bursty arrivals, task-typed prompt & output lengths
  kv_cache.py       Paged KV-cache block manager (vLLM-style block tables)
  cost_model.py     Roofline latency model of one GPU iteration
  predictor.py      Online output-length predictor (per task type)
  engine.py         Discrete-event serving loop shared by all schedulers
  metrics.py        TTFT, TPOT, E2E percentiles, throughput, SLO goodput
  schedulers/       static, dynamic, continuous, chunked, adaptive
  gpu/              real PyTorch model, paged attention, executor, profiler
benchmarks/         sweeps, ablation, plotting
tests/              pytest unit + integration tests
docs/               design notes and experiment guide
```

See `docs/DESIGN.md` for the full design and `docs/EXPERIMENTS.md` for how to reproduce
every chart in the presentation.
