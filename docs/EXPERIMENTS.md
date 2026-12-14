# Experiments

Reproduce everything:

```bash
python benchmarks/run_sweep.py      # ~1-2 min, writes results/*.csv
python benchmarks/plot_results.py   # writes results/figures/*.png
```

Default setup: A100-40GB, Llama-2-7B fp16, KV capacity 39,291 tokens (2,455 blocks
of 16), 300 s of Poisson arrivals, mixed workload (55 % chat, 25 % summarize,
20 % code; mean prompt ≈ 700, mean output ≈ 270 tokens). SLO: TTFT ≤ 2 s, TPOT ≤ 100 ms.

## E1 – Load sweep (fig_slo_vs_rate, fig_ttft_p99, fig_itl_stall, fig_throughput)

| rate (req/s) | metric | continuous | chunked (512) | **adaptive** |
|---|---|---|---|---|
| 3.5 | SLO met | 98.9 % | 100 % | **99.9 %** |
| 4.0 | SLO met | 55.4 % | 99.7 % | **99.9 %** |
| 4.5 | SLO met | 39.5 % | 44.0 % | **99.0 %** |
| 4.5 | goodput (req/s) | 1.46 | 1.79 | **4.12** |
| 4.5 | p99 TTFT | 37.2 s | 8.4 s | **1.9 s** |
| 4.5 | p99 inter-token gap | 256 ms | 48 ms | **32 ms** |
| 4.5 | preemptions | 88 | 237 | **11** |
| 5.0 | SLO met | 27.8 % | 32.5 % | **84.5 %** |

Capacity at ≥ 99 % SLO: continuous 3.5, chunked 4.0, **adaptive 4.5 req/s** (+29 %
vs continuous). Static/dynamic batching manage only ~140 tok/s (5–7× less) because
every batch waits for its longest request; they miss the SLO at every rate tested.

## E2 – Fixed budget vs adaptive in three scenarios (fig_budget_robustness)

SLO attainment at high load:

| scenario | 128 | 256 | 512 | 1024 | 2048 | **adaptive** |
|---|---|---|---|---|---|---|
| A100 + 7B, chat, 5 req/s | 31.0 | 82.0 | 32.5 | 31.3 | 31.0 | **84.5** |
| A100 + 7B, RAG, 4 req/s | 2.2 | 31.8 | 4.3 | 3.4 | 3.2 | **35.5** |
| L4 + TinyLlama, chat, 20 req/s | 0.7 | 3.6 | 78.9 | 100 | 64.6 | **99.7** |

The best fixed budget is 256 on the A100 but 1024 on the L4, and the wrong choice
loses up to 96 points. Adaptive needs no tuning and matches or beats the best.

## E3 – Burstiness at 4 req/s (fig_burst)

| CV of arrivals | continuous | chunked (256) | adaptive |
|---|---|---|---|
| 1 (Poisson) | 55.4 | 100 | 99.9 |
| 2 | 20.7 | 83.9 | 88.6 |
| 3 | 16.5 | 59.2 | 60.4 |
| 4 | 11.7 | 14.1 | 14.0 |

## E4 – Ablation at 5 req/s, 3 seeds (fig_ablation)

| variant | SLO met | preemptions |
|---|---|---|
| adaptive (full) | 90.7 % | 33 |
| − SJF / aging (FCFS) | 87.3 % | 30 |
| − memory reserve | 93.0 % | 118 |
| − catch-up mode | 91.0 % | 33 |
| knee → AIMD controller | 21.4 % | 18 |
| knee → fixed 512 | 39.4 % | 76 |
| cost model 30 % wrong | 86.2 % | 17 |

Reading: the knee controller is the biggest win; SJF adds ~3 points; the memory
reserve trades ~2 points of SLO for 3.6× fewer preemptions (worth it on real GPUs,
where recompute is costlier); catch-up does nothing here because this scenario is
memory-bound (it matters on the L4, see E2).

## E5 – Burst timeline (fig_timeline)

2 req/s → 8 req/s burst (60–90 s) → 2 req/s. The budget jumps to ~700 tokens when
idle (latency mode), settles at the knee (~250–330) under load, and the queue
drains much faster than with continuous batching.

## Real GPU (run on Colab / lab GPU)

```bash
pip install torch transformers
python -m adaptbatch.gpu.profile --model gpt2 --out results/calibration.json
python -m adaptbatch.gpu.run_real --model gpt2 --scheduler all --rate 20 \
       --num-requests 300 --calibration results/calibration.json --num-blocks 1024
```

Increase `--rate` until continuous batching starts missing the SLO; lower
`--num-blocks` to create memory pressure. Put the printed table in the report.
