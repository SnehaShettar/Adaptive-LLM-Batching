# Design

## 1. Problem statement

Serve a stream of LLM requests on one GPU so that **as many requests as possible meet
their latency SLO** (goodput), while keeping throughput high and never starving anyone.

* A request = prompt (known length) + output (unknown length, ends at EOS).
* SLO used in this project: **TTFT ≤ 2 s** and **TPOT ≤ 100 ms** (both must hold).
* Decision every iteration: *which* requests run, and *how many tokens* of each.

## 2. Why this is hard (the GPU view)

| Phase | Work | Bottleneck on an A100 with a 7B model |
|---|---|---|
| Prefill (prompt) | all prompt tokens in parallel | **compute** (tensor cores) |
| Decode (each new token) | 1 token per request per step | **memory bandwidth** (read 13.4 GB of weights + KV cache) |

* Batching decode is nearly free: reading weights once serves 32 requests as fast as 1
  (15 ms vs 26 ms in our model) – this is *why* we batch.
* KV cache: 0.5 MB per token for Llama-2-7B, so a 40 GB GPU holds only ~39 k tokens
  across all requests. Memory, not compute, limits batch size.
* Output lengths are unknown and heavy-tailed: one 1000-token answer can block a batch.

## 3. System architecture

```
 arrivals ──► Workload ──► Engine loop ─────────────────────────────┐
                          │ schedule(now) ──► Scheduler (policy)     │
                          │                   ├ waiting / running    │
                          │                   ├ BlockManager (paged KV)
                          │                   └ Predictor / latency model
                          │ execute(batch) ──► Executor              │
                          │                   ├ SimExecutor (roofline)
                          │                   └ TorchExecutor (real GPU, paged attention)
                          └ apply tokens, finish, metrics ◄──────────┘
```

Everything above the executor is shared, so a scheduler tested in the simulator
runs unchanged on the GPU.

### Token accounting (request.py)
`pending = prompt_len + generated − computed`. Scheduling *n* tokens advances
`computed`; when `computed` catches up, a token is sampled. This one rule covers
prefill, chunked prefill, decode and recompute after preemption.

### Paged KV cache (kv_cache.py, gpu/model.py)
16-token blocks; each request has a block table. No external fragmentation, ≤15
wasted slots per request. In the GPU engine the block ids index a
`[layer, block, slot, head, dim]` tensor; attention gathers K/V through the table.

### Ragged batch forward (gpu/model.py)
One forward pass takes tokens of many requests: linear layers run on all T tokens
at once (one big GEMM), attention is per request with a causal mask offset by its
cached context. Verified equal to a plain dense forward and to one-by-one greedy
decoding (tests/test_gpu_engine.py), including after preemption.

## 4. Schedulers

| | Batching unit | Admission | Prefill | Preemption |
|---|---|---|---|---|
| static | whole batch, run to completion | when B requests queued | padded, one shot | none (reserves max length) |
| dynamic | same | B requests **or** timeout | padded, one shot | none |
| continuous | iteration | FCFS when KV fits | prefill-only steps (stall decodes) | newest request, recompute |
| chunked | iteration, ≤ budget tokens | FCFS | chunked, mixed with decodes | newest |
| **adaptive** | iteration, **budget chosen per step** | **SJF + aging, memory reserve** | chunked | **longest predicted remaining** |

## 5. The adaptive scheduler (schedulers/adaptive.py)

**A. Roofline-knee batch sizing.** Decode steps are memory-bound, so prompt tokens
added to the same step use idle tensor cores for free until compute time equals
memory time (the *knee*). Each step we binary-search the largest prefill chunk with
`compute ≤ memory`. The knee moves with the number of running requests and their
context length (176 → 304 → 512 tokens for 16 / 48 / 96 decoders, see
`fig_roofline.png`), so no fixed budget can be right all the time.

**Latency mode.** GPU nearly idle (≤ 1 pending prompt, ≤ 8 decoders): allow steps up to
0.6 × TPOT SLO so a lone prompt finishes in one step (low TTFT at light load).

**Catch-up mode.** Oldest waiting request has used > 25 % of its TTFT budget *and* KV
cache < 50 % full (compute is the bottleneck): go past the knee up to 0.6 × TPOT SLO,
spending TPOT slack to rescue TTFT. If KV is the bottleneck we don't – faster
admission would only cause preemptions.

**B. SJF with aging.** `score = predicted remaining work (s) − 2 × waiting time (s)`.
Short jobs first cuts head-of-line blocking; aging prevents starvation.

**C. Output-length predictor.** Per-task EMA of observed lengths, learned online.

**D. Memory-aware admission.** Keep 10 % of running requests' predicted KV growth free;
evict the request with most predicted remaining work when forced.

**Self-correction.** The scheduler tracks measured/predicted step time; with a 30 %
wrong cost model, SLO attainment drops only from 90.7 % to 86.2 % (ablation).

## 6. Assumptions and limitations (be honest in the viva)

* Simulator results use a roofline model, not real kernels; the GPU engine and the
  profiler exist to check and calibrate it. Report real GPU numbers separately.
* In the simulator the adaptive scheduler's latency model equals the simulator's
  (an oracle); the 30 %-miscalibration ablation measures sensitivity to that.
* Our attention is gather + `scaled_dot_product_attention`, not a fused
  PagedAttention kernel; it copies KV every step, so it is slower than vLLM.
* Single GPU, single model, no tensor parallelism, no prefix caching, no swapping
  to CPU (recompute only), no speculative decoding.
* Output lengths are synthetic (log-normal); real traces (ShareGPT, Azure) are a
  good extension.
